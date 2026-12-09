"""API 입력 모델."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Password(BaseModel):
    password: str = Field(min_length=1, max_length=128)


class Comment(Password):
    @field_validator("password")
    @classmethod
    def nonblank_password(cls, value):
        if not value.strip():
            raise ValueError("삭제 비밀번호를 입력해 주세요.")
        return value

    name: str = Field(min_length=1, max_length=40)
    body: str = Field(min_length=1, max_length=4000)
    parent: int | None = Field(default=None, gt=0)

    @field_validator("name", "body", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value


class Reaction(BaseModel):
    active: bool


class ReadNotifications(BaseModel):
    last_id: int = Field(ge=0)


Topic = Literal["assembly", "law", "election", "party", "free"]


class Post(Comment):
    tags: list[Topic] | None = Field(default=None, max_length=5)

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, value):
        return list(dict.fromkeys(value)) if value is not None else None

    category: Literal["assembly", "law", "election", "party", "free"] = "free"
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title", mode="before")
    @classmethod
    def trim_title(cls, value):
        return cls.trim(value)
