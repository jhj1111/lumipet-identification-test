from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np
from lumipet.core.types import MatchResult
from lumipet.utils import LOGGER

class TrackState:
    """트랙 하나의 시간 상태.

    임베딩을 누적하지 않는다. 매 매칭 프레임의 결과(MatchResult)를 창에 쌓고
    라벨별 유사도 합으로 표시 라벨을 정한다. 임베딩을 누적하면 개체가 바뀌었을 때
    평균이 옛 개체에 고정되어 라벨이 뒤집히지 않는다.
    """
    def __init__(self, track_id: int, vote_window: int = 5):
        self.track_id = track_id
        self.votes: Deque[MatchResult] = deque(maxlen=vote_window)
        self.committed: Optional[MatchResult] = None
        self.last_embedding: Optional[np.ndarray] = None
        self.frame_count = 0
        self.state = "Unknown"  # "Unknown", "Candidate", "Locked"
        self.last_match_frame = -9999
        
    def should_match(self, candidate_interval: int, lock_interval: int, unknown_interval: int) -> bool:
        """Determine if a re-matching step is required."""
        if self.state == "Unknown":
            return (self.frame_count - self.last_match_frame) >= unknown_interval
        elif self.state == "Candidate":
            return (self.frame_count - self.last_match_frame) >= candidate_interval
        elif self.state == "Locked":
            return (self.frame_count - self.last_match_frame) >= lock_interval
        return True

    def update_state(self, similarity: float, th_candidate: float, th_lock: float, th_hysteresis: float):
        """Perform state transition based on similarity thresholds."""
        old_state = self.state
        if similarity >= th_lock:
            self.state = "Locked"
        elif similarity >= th_candidate:
            self.state = "Candidate"
        else:
            self.state = "Unknown"
            
        # Hysteresis unlock
        if old_state == "Locked" and similarity < th_hysteresis:
            self.state = "Unknown"

    def fuse_votes(self) -> MatchResult:
        """최근 매칭 결과를 라벨별 유사도 합으로 융합한다.

        faiss.py 의 kNN voting 과 같은 규칙을 시간축에 적용한 것이다.
        matcher 는 임계값 미달 시 라벨을 "Unknown" 으로 뭉개므로 그 결과는
        라벨로 투표시키지 않고 "known 이 절반 이상인가" 라는 게이트로만 쓴다.
        """
        if not self.votes:
            return MatchResult(cat_id="Unknown", similarity=0.0, is_known=False)

        known = [v for v in self.votes if v.is_known]
        if len(known) * 2 < len(self.votes):
            return MatchResult(cat_id="Unknown", similarity=0.0, is_known=False)

        sims: Dict[str, List[float]] = {}
        for v in known:
            sims.setdefault(v.cat_id, []).append(v.similarity)

        # 합계가 같으면 더 최근에 등장한 라벨을 택한다.
        recency = {v.cat_id: i for i, v in enumerate(known)}
        best = max(sims, key=lambda label: (sum(sims[label]), recency[label]))
        return MatchResult(
            cat_id=best,
            similarity=sum(sims[best]) / len(sims[best]),
            is_known=True,
        )

    def record_match(
        self,
        embedding: np.ndarray,
        match_res: MatchResult,
        th_candidate: float,
        th_lock: float,
        th_hysteresis: float,
    ) -> None:
        """매칭 결과를 창에 기록하고 표시 라벨과 상태를 갱신한다."""
        prev_label = self.committed.cat_id if self.committed is not None else None
        prev_state = self.state

        switched = (
            match_res.is_known
            and self.committed is not None
            and self.committed.is_known
            and match_res.cat_id != self.committed.cat_id
        )
        if switched:
            self.votes.clear()

        self.votes.append(match_res)
        self.committed = self.fuse_votes()
        self.last_embedding = embedding

        if switched:
            # 강등을 이번 프레임에 확정한다. 창을 비운 직후의 높은 유사도로
            # update_state 를 부르면 방금 내린 강등이 되돌아간다.
            self.state = "Unknown"
        else:
            self.update_state(self.committed.similarity, th_candidate, th_lock, th_hysteresis)

        if switched:
            LOGGER.debug(
                f"Track {self.track_id} identity switch {prev_label} -> {self.committed.cat_id} "
                f"(frame sim {match_res.similarity:.3f}); votes cleared, demoted to Unknown"
            )
        elif self.committed.cat_id != prev_label or self.state != prev_state:
            LOGGER.debug(
                f"Track {self.track_id} label {prev_label} -> {self.committed.cat_id} "
                f"(fused {self.committed.similarity:.3f}, votes {len(self.votes)}, "
                f"state {prev_state} -> {self.state})"
            )

        self.last_match_frame = self.frame_count
        self.frame_count += 1

class TrackStateManager:
    """모든 트랙의 상태를 관리하고 LRU 로 축출한다.

    TODO(트랙 병합): 한 개체가 여러 트랙으로 쪼개지면 누적 이력이 매번 버려진다.
    lulu_03(고양이 1마리)에서 트래커 파라미터 조정 후에도 트랙 5개로 갈렸고, 최대 트랙의
    프레임 점유율은 40%에 그쳤다. IoU 연관만으로는 가림·이탈 구간을 잇지 못한다.
    끊긴 트랙을 사후 병합하는 방안을 별도 작업으로 다룬다.
    측정 근거는 dev/notes/2026-08-22-similarity-diagnosis.md §9.
    """
    def __init__(self, max_tracks: int = 1000, vote_window: int = 5):
        self.tracks: Dict[int, TrackState] = {}
        self.max_tracks = max_tracks
        self.vote_window = vote_window

    def get_match(self, track_id: int) -> Optional[Tuple[np.ndarray, MatchResult]]:
        """표시 라벨과 마지막 프레임 임베딩을 돌려주고 LRU 순서를 갱신한다."""
        if track_id in self.tracks and self.tracks[track_id].committed is not None:
            state = self.tracks.pop(track_id)
            self.tracks[track_id] = state
            return state.last_embedding, state.committed
        return None

    def ensure(self, track_id: int) -> TrackState:
        """트랙 상태를 얻거나 만들고 LRU 순서를 갱신한다.

        용량이 차면 가장 오래 안 쓴 트랙을 축출한다. 기존 트랙도 맨 뒤로 옮기므로,
        매칭 경로만 타는 활성 트랙이 축출 후보로 남지 않는다.
        """
        if track_id not in self.tracks and len(self.tracks) >= self.max_tracks:
            evicted = next(iter(self.tracks))   # 삽입 순서상 가장 오래된 트랙
            self.tracks.pop(evicted)
            LOGGER.debug(f"Track {evicted} evicted (LRU, max_tracks={self.max_tracks})")

        if track_id not in self.tracks:
            self.tracks[track_id] = TrackState(track_id, vote_window=self.vote_window)
            LOGGER.debug(
                f"Track {track_id} created (vote_window={self.vote_window}, "
                f"tracked={len(self.tracks)}/{self.max_tracks})"
            )
        else:
            self.tracks[track_id] = self.tracks.pop(track_id)   # LRU 갱신

        return self.tracks[track_id]

    def update_track(
        self,
        track_id: int,
        embedding: np.ndarray,
        match_res: MatchResult,
        th_candidate: float,
        th_lock: float,
        th_hysteresis: float,
    ) -> None:
        """트랙을 확보하고 매칭 결과를 기록한다.

        NOTE: 프로덕션 코드는 이 메서드를 부르지 않는다. 예측기는 배치 추출 경계 때문에
        ensure(Pass 1)와 record_match(Pass 2)를 따로 호출한다.
        """
        self.ensure(track_id).record_match(
            embedding, match_res, th_candidate, th_lock, th_hysteresis
        )
