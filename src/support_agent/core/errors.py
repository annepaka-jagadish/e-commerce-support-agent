from __future__ import annotations


class AppError(Exception):
    code = "APP_ERROR"
    http_status = 500
    message = "Internal error"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.message)
        if message:
            self.message = message


class InvalidEmail(AppError):
    code = "INVALID_EMAIL"
    http_status = 400
    message = "Invalid email address"


class PasswordRequired(AppError):
    code = "PASSWORD_REQUIRED"
    http_status = 400
    message = "Password required"


class InvalidCredentials(AppError):
    # Generic on purpose — never reveals whether the email exists.
    code = "INVALID_CREDENTIALS"
    http_status = 401
    message = "Invalid email or password"


class Unauthenticated(AppError):
    code = "UNAUTHENTICATED"
    http_status = 401
    message = "Authentication required"


class InvalidToken(AppError):
    code = "INVALID_TOKEN"
    http_status = 401
    message = "Invalid or expired token"


class AccountDisabled(AppError):
    code = "ACCOUNT_DISABLED"
    http_status = 403
    message = "Account disabled"


class EmailAlreadyRegistered(AppError):
    code = "EMAIL_ALREADY_REGISTERED"
    http_status = 409
    message = "Email already registered"


class EmailExistsUseLogin(AppError):
    code = "EMAIL_EXISTS_USE_LOGIN"
    http_status = 409
    message = "This email already has a store account — sign in with it"


class ConversationNotFound(AppError):
    """Missing or not owned by the caller. Same answer for both, so ids can't be enumerated."""

    code = "CONVERSATION_NOT_FOUND"
    http_status = 404
    message = "Conversation not found."


class ConversationBusy(AppError):
    code = "CONVERSATION_BUSY"
    http_status = 409
    message = "A previous message in this conversation is still being processed."


class ServiceUnavailable(AppError):
    code = "SERVICE_UNAVAILABLE"
    http_status = 503
    message = "The assistant is temporarily unavailable. Please try again."


class InvalidCursor(AppError):
    code = "INVALID_CURSOR"
    http_status = 400
    message = "The pagination cursor is invalid."
