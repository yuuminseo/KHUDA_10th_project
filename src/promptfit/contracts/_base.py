"""모든 계약 모델의 공통 설정."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    """수정할 수 없고, 정의하지 않은 필드를 거부하는 기본 모델."""

    model_config = ConfigDict(frozen=True, extra="forbid")


NonEmptyStr = Annotated[str, Field(min_length=1)]
Score = Annotated[float, Field(ge=0, le=1)]
