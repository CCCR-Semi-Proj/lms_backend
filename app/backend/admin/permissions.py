from app.backend.admin.schemas import RolePermission
from app.backend.auth.accounts import UserRole

API_PREFIX = "/api"
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")
ROLES: tuple[UserRole, ...] = ("learner", "instructor", "admin")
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

    # This table lists tools exposed directly to a role. Tutor tools run inside its API.
    return [RolePermission(role=role, apis=sorted(apis[role]), mcpTools=[]) for role in ROLES]
