"""Lecturer authentication router (F1): OAuth2 password login."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from backend.auth.auth import (
    ADMIN_PASSWORD_HASH,
    ADMIN_USERNAME,
    create_access_token,
    verify_password,
)
from backend.models.models import Token

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=Token)
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    """Authenticate the lecturer and return a short-lived bearer token."""
    if form.username != ADMIN_USERNAME or not verify_password(
        form.password, ADMIN_PASSWORD_HASH
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(
        access_token=create_access_token(subject=ADMIN_USERNAME),
        token_type="bearer",
    )