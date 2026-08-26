"""배포 도메인 벤치마크.

학습 홀드아웃(원본 사진)과 배포 입력(영상 YOLO 크롭)은 도메인이 달라서, 학습 지표만
보고 모델·체크포인트를 고르면 배포에서 더 나쁜 쪽을 선택하게 된다.
근거: dev/specs/2026-08-25-deploy-validation-set.md §1
"""
from reid.benchmark.dataset import BenchmarkItem, BenchmarkSet
from reid.benchmark.protocol import evaluate

__all__ = ["BenchmarkItem", "BenchmarkSet", "evaluate"]
