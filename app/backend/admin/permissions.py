from app.backend.admin.schemas import RolePermission
from app.backend.auth.accounts import UserRole

API_PREFIX = "/api"
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")
ROLES: tuple[UserRole, ...] = ("learner", "instructor", "admin")
MCP_TOOLS_BY_ROLE: dict[UserRole, tuple[str, ...]] = {
    "learner": (
        "grade_get_appeal_attempt",
        "learning_history_get_completed_units",
        "learning_history_get_recent_attempts",
        "question_bank_get_questions",
    ),
    "instructor": ("grade_apply_appeal_correction", "grade_get_appeal_attempt"),
    "admin": (),
}
ROLE_BY_TAG: dict[str, UserRole] = {
    "learning": "learner",
    "assessment": "learner",
    "vision": "learner",
    "tutor": "learner",
    "admin": "admin",
}


def roles_for_operation(path: str, tags: list[str]) -> tuple[UserRole, ...]:
    if path == "/auth/me" and "auth" in tags:
        return ROLES
    if "hitl" in tags:
        return ("instructor",) if path.startswith("/hitl/") else ("learner",)
    return tuple(ROLE_BY_TAG[tag] for tag in tags if tag in ROLE_BY_TAG)


def read_role_permissions(paths: dict) -> list[RolePermission]:
    apis: dict[UserRole, set[str]] = {role: set() for role in ROLES}
    for full_path, operations in paths.items():
        if not full_path.startswith(f"{API_PREFIX}/"):
            continue
        path = full_path.removeprefix(API_PREFIX)
        for method in HTTP_METHODS:
            operation = operations.get(method)
            if not operation or not operation.get("security"):
                continue
            for role in roles_for_operation(path, operation.get("tags", [])):
                apis[role].add(f"{method.upper()} {path}")

    # Display only: each MCP tool still enforces its own role and resource restrictions.
    return [RolePermission(role=role, apis=sorted(apis[role]), mcpTools=list(MCP_TOOLS_BY_ROLE[role])) for role in ROLES]
