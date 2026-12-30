"""3단계. 의도 판단: 작업 유형, 슬롯 값, 신뢰도를 예측한다."""

from typing import Protocol

from ...contracts.pipeline import IntentInput, IntentPrediction


class IntentJudge(Protocol):
    """규칙 기반 판단기와 학습 모델이 함께 따르는 인터페이스."""

    def predict(self, intent_input: IntentInput) -> IntentPrediction:
        """작업 유형의 모든 조건과 입력에 있는 모든 모호한 표현에 대해 예측을 하나씩 반환한다."""
        ...
