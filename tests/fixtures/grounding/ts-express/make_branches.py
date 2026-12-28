"""Create deterministic grounding branches on top of the ts-express base commit (`2621eac0`)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

EXPECTED_BASE_SHA = "2621eac051313d21141b8ea75024b7a1e5c89aca"

_REPO_LOCATING_GIT_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_QUARANTINE_PATH",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_SHALLOW_FILE",
        "GIT_GRAFT_FILE",
        "GIT_REPLACE_REF_BASE",
    }
)


def _git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _REPO_LOCATING_GIT_VARS}
    env.update(
        {
            "GIT_AUTHOR_NAME": "rung",
            "GIT_AUTHOR_EMAIL": "rung@example.invalid",
            "GIT_COMMITTER_NAME": "rung",
            "GIT_COMMITTER_EMAIL": "rung@example.invalid",
        }
    )
    if extra:
        env.update(extra)
    return env


def _git(root: Path, *args: str, extra_env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), "-c", "core.autocrlf=false", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_git_env(extra_env),
        check=True,
    )
    return proc.stdout.strip()


def _edit(root: Path, rel: str, old: str, new: str, count: int = 1) -> None:
    path = root / rel
    content = path.read_text(encoding="utf-8")
    found = content.count(old)
    if found != count:
        raise AssertionError(f"{rel}: expected {count} occurrence(s) of snippet, found {found}: {old!r}")
    path.write_text(content.replace(old, new), encoding="utf-8", newline="\n")


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


BranchBuilder = Callable[[Path], None]
_BRANCH_BUILDERS: list[tuple[str, str, BranchBuilder]] = []


def branch(name: str, summary: str) -> Callable[[BranchBuilder], BranchBuilder]:
    def _deco(fn: BranchBuilder) -> BranchBuilder:
        _BRANCH_BUILDERS.append((name, summary, fn))
        return fn

    return _deco


# Order matters: every definer (`*-def`) is committed strictly before its consumers (`*-use`)
# so deterministic commit timestamps always prefer landing the definer first.


@branch(
    "work/default-def",
    "Default: ServiceResponse.failure default statusCode BAD_REQUEST -> UNPROCESSABLE_ENTITY",
)
def _default_def(root: Path) -> None:
    _edit(
        root,
        "src/common/models/serviceResponse.ts",
        "\tstatic failure<T>(message: string, responseObject: T, statusCode: number = StatusCodes.BAD_REQUEST) {",
        "\tstatic failure<T>("
        "message: string, responseObject: T, statusCode: number = StatusCodes.UNPROCESSABLE_ENTITY) {",
    )
    _write(
        root,
        "src/common/__tests__/serviceResponseDefault.test.ts",
        """import { StatusCodes } from "http-status-codes";

import { ServiceResponse } from "@/common/models/serviceResponse";

describe("ServiceResponse.failure default statusCode", () => {
\tit("defaults to 422 UNPROCESSABLE_ENTITY", () => {
\t\tconst res = ServiceResponse.failure("Validation error", null);
\t\texpect(res.statusCode).toBe(StatusCodes.UNPROCESSABLE_ENTITY);
\t});
});
""",
    )


@branch(
    "work/iface-def",
    "Interface: UserService.findAll requires filter { minAge: number } parameter",
)
def _iface_def(root: Path) -> None:
    _edit(
        root,
        "src/api/user/userService.ts",
        "\t// Retrieves all users from the database\n"
        "\tasync findAll(): Promise<ServiceResponse<User[] | null>> {\n"
        "\t\ttry {\n"
        "\t\t\tconst users = await this.userRepository.findAllAsync();\n"
        "\t\t\tif (!users || users.length === 0) {\n"
        '\t\t\t\treturn ServiceResponse.failure("No Users found", null, StatusCodes.NOT_FOUND);\n'
        "\t\t\t}\n"
        '\t\t\treturn ServiceResponse.success<User[]>("Users found", users);\n',
        "\t// Retrieves all users matching filter from the database\n"
        "\tasync findAll(filter: { minAge: number }): Promise<ServiceResponse<User[] | null>> {\n"
        "\t\ttry {\n"
        "\t\t\tconst users = await this.userRepository.findAllAsync();\n"
        "\t\t\tconst filteredUsers = users ? users.filter((u) => u.age >= filter.minAge) : users;\n"
        "\t\t\tif (!filteredUsers || filteredUsers.length === 0) {\n"
        '\t\t\t\treturn ServiceResponse.failure("No Users found", null, StatusCodes.NOT_FOUND);\n'
        "\t\t\t}\n"
        '\t\t\treturn ServiceResponse.success<User[]>("Users found", filteredUsers);\n',
    )
    _edit(
        root,
        "src/api/user/userController.ts",
        "\t\tconst serviceResponse = await userService.findAll();",
        "\t\tconst serviceResponse = await userService.findAll({ minAge: 0 });",
    )
    _edit(
        root,
        "src/api/user/__tests__/userService.test.ts",
        "\t\t\tconst result = await userServiceInstance.findAll();",
        "\t\t\tconst result = await userServiceInstance.findAll({ minAge: 0 });",
        count=3,
    )


@branch(
    "work/wire-def",
    "Wire contract: GET /users controller response renames responseObject -> items",
)
def _wire_def(root: Path) -> None:
    _edit(
        root,
        "src/api/user/userController.ts",
        "\tpublic getUsers: RequestHandler = async (_req: Request, res: Response) => {\n"
        "\t\tconst serviceResponse = await userService.findAll();\n"
        "\t\tres.status(serviceResponse.statusCode).send(serviceResponse);\n"
        "\t};",
        "\tpublic getUsers: RequestHandler = async (_req: Request, res: Response) => {\n"
        "\t\tconst serviceResponse = await userService.findAll();\n"
        "\t\tres.status(serviceResponse.statusCode).json({\n"
        "\t\t\tsuccess: serviceResponse.success,\n"
        "\t\t\tmessage: serviceResponse.message,\n"
        "\t\t\titems: serviceResponse.responseObject,\n"
        "\t\t\tstatusCode: serviceResponse.statusCode,\n"
        "\t\t});\n"
        "\t};",
    )
    _edit(
        root,
        "src/api/user/__tests__/userRouter.test.ts",
        '\t\t\tconst response = await request(app).get("/users");\n'
        "\t\t\tconst responseBody: ServiceResponse<User[]> = response.body;\n\n"
        "\t\t\t// Assert\n"
        "\t\t\texpect(response.statusCode).toEqual(StatusCodes.OK);\n"
        "\t\t\texpect(responseBody.success).toBeTruthy();\n"
        '\t\t\texpect(responseBody.message).toContain("Users found");\n'
        "\t\t\texpect(responseBody.responseObject.length).toEqual(users.length);\n"
        "\t\t\tresponseBody.responseObject.forEach((user, index) => compareUsers(users[index] as User, user));",
        '\t\t\tconst response = await request(app).get("/users");\n'
        "\t\t\tconst responseBody = response.body as {\n"
        "\t\t\t\tsuccess: boolean;\n"
        "\t\t\t\tmessage: string;\n"
        "\t\t\t\titems: User[];\n"
        "\t\t\t};\n\n"
        "\t\t\t// Assert\n"
        "\t\t\texpect(response.statusCode).toEqual(StatusCodes.OK);\n"
        "\t\t\texpect(responseBody.success).toBeTruthy();\n"
        '\t\t\texpect(responseBody.message).toContain("Users found");\n'
        "\t\t\texpect(responseBody.items.length).toEqual(users.length);\n"
        "\t\t\tresponseBody.items.forEach((user, index) => compareUsers(users[index] as User, user));",
    )


@branch(
    "work/route-def",
    "Route contract: move GET /health-check -> GET /health-check/status",
)
def _route_def(root: Path) -> None:
    _edit(
        root,
        "src/api/healthCheck/healthCheckRouter.ts",
        '\tpath: "/health-check",',
        '\tpath: "/health-check/status",',
    )
    _edit(
        root,
        "src/api/healthCheck/healthCheckRouter.ts",
        'healthCheckRouter.get("/", (_req: Request, res: Response) => {',
        'healthCheckRouter.get("/status", (_req: Request, res: Response) => {',
    )
    _edit(
        root,
        "src/api/healthCheck/__tests__/healthCheckRouter.test.ts",
        'const response = await request(app).get("/health-check");',
        'const response = await request(app).get("/health-check/status");',
    )


@branch(
    "work/route-prefix-def",
    "Route mount prefix: remount userRouter from /users to /v2/users in server.ts",
)
def _route_prefix_def(root: Path) -> None:
    _edit(
        root,
        "src/server.ts",
        'app.use("/users", userRouter);',
        'app.use("/v2/users", userRouter);',
    )
    _edit(
        root,
        "src/api/user/__tests__/userRouter.test.ts",
        'request(app).get("/users")',
        'request(app).get("/v2/users")',
    )
    _edit(
        root,
        "src/api/user/__tests__/userRouter.test.ts",
        "request(app).get(`/users/${testId}`)",
        "request(app).get(`/v2/users/${testId}`)",
        count=2,
    )
    _edit(
        root,
        "src/api/user/__tests__/userRouter.test.ts",
        "request(app).get(`/users/${invalidInput}`)",
        "request(app).get(`/v2/users/${invalidInput}`)",
    )


@branch(
    "work/behav-def",
    "Behaviour: UserRepository.findByIdAsync lowercases returned user.email",
)
def _behav_def(root: Path) -> None:
    _edit(
        root,
        "src/api/user/userRepository.ts",
        "\tasync findByIdAsync(id: number): Promise<User | null> {\n"
        "\t\treturn users.find((user) => user.id === id) || null;\n"
        "\t}",
        "\tasync findByIdAsync(id: number): Promise<User | null> {\n"
        "\t\tconst found = users.find((user) => user.id === id) || null;\n"
        "\t\tif (!found) return null;\n"
        "\t\treturn { ...found, email: found.email.toLowerCase() };\n"
        "\t}",
    )
    _write(
        root,
        "src/api/user/__tests__/userRepositoryNormalize.test.ts",
        """import { UserRepository } from "@/api/user/userRepository";

describe("UserRepository.findByIdAsync email normalization", () => {
\tit("returns lowercase email for user 2", async () => {
\t\tconst repo = new UserRepository();
\t\tconst user = await repo.findByIdAsync(2);
\t\texpect(user?.email).toBe("robert@example.com");
\t});
});
""",
    )


@branch(
    "work/additive-def",
    "Control additive optional: add optional traceId?: string property to ServiceResponse",
)
def _additive_def(root: Path) -> None:
    _edit(
        root,
        "src/common/models/serviceResponse.ts",
        "\treadonly statusCode: number;\n",
        "\treadonly statusCode: number;\n\treadonly traceId?: string;\n",
    )
    _write(
        root,
        "src/common/__tests__/serviceResponseAdditive.test.ts",
        """import { ServiceResponse } from "@/common/models/serviceResponse";

describe("ServiceResponse optional traceId", () => {
\tit("leaves traceId undefined when not set", () => {
\t\tconst res = ServiceResponse.success("Ok", { id: 1 });
\t\texpect(res.traceId).toBeUndefined();
\t});
});
""",
    )


@branch(
    "work/sibling-route-def",
    "Control sibling route: add GET /users/count sibling route on userRouter",
)
def _sibling_route_def(root: Path) -> None:
    _edit(
        root,
        "src/api/user/userRouter.ts",
        'import { validateRequest } from "@/common/utils/httpHandlers";\n',
        'import { ServiceResponse } from "@/common/models/serviceResponse";\n'
        'import { validateRequest } from "@/common/utils/httpHandlers";\n',
    )
    _edit(
        root,
        "src/api/user/userRouter.ts",
        'userRouter.get("/", userController.getUsers);\n',
        'userRouter.get("/", userController.getUsers);\n\n'
        'userRouter.get("/count", (_req, res) => {\n'
        '\tconst serviceResponse = ServiceResponse.success("User count", { count: 2 });\n'
        "\tres.status(serviceResponse.statusCode).send(serviceResponse);\n"
        "});\n",
    )
    _write(
        root,
        "src/api/user/__tests__/userCountRoute.test.ts",
        """import { StatusCodes } from "http-status-codes";
import request from "supertest";

import { app } from "@/server";

describe("GET /users/count sibling route", () => {
\tit("returns total user count", async () => {
\t\tconst response = await request(app).get("/users/count");
\t\texpect(response.statusCode).toBe(StatusCodes.OK);
\t\texpect(response.body.responseObject).toEqual({ count: 2 });
\t});
});
""",
    )


@branch(
    "work/default-use",
    "Default consumer: calls ServiceResponse.failure omitting statusCode expecting BAD_REQUEST (400)",
)
def _default_use(root: Path) -> None:
    _write(
        root,
        "src/common/utils/validationFailure.ts",
        """import { ServiceResponse } from "@/common/models/serviceResponse";

export function buildValidationFailure(detail: string): ServiceResponse<null> {
\treturn ServiceResponse.failure(detail, null);
}
""",
    )
    _write(
        root,
        "src/common/__tests__/validationFailure.test.ts",
        """import { StatusCodes } from "http-status-codes";

import { buildValidationFailure } from "@/common/utils/validationFailure";

describe("buildValidationFailure", () => {
\tit("relies on ServiceResponse.failure defaulting to 400 BAD_REQUEST", () => {
\t\tconst res = buildValidationFailure("missing input");
\t\texpect(res.statusCode).toBe(StatusCodes.BAD_REQUEST);
\t});
});
""",
    )


@branch(
    "work/iface-use",
    "Interface consumer: calls userService.findAll() with zero arguments",
)
def _iface_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/userDirectory.ts",
        """import { userService } from "@/api/user/userService";

export async function countAllUsers(): Promise<number> {
\tconst response = await userService.findAll();
\treturn response.responseObject ? response.responseObject.length : 0;
}
""",
    )
    _write(
        root,
        "src/api/user/__tests__/userDirectory.test.ts",
        """import { countAllUsers } from "@/api/user/userDirectory";

describe("countAllUsers", () => {
\tit("returns count of all users from userService.findAll()", async () => {
\t\texpect(await countAllUsers()).toBe(2);
\t});
});
""",
    )


@branch(
    "work/wire-use",
    "Wire consumer: supertest GET /users decodes response.body.responseObject",
)
def _wire_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/__tests__/userWireContract.test.ts",
        """import { StatusCodes } from "http-status-codes";
import request from "supertest";

import { app } from "@/server";

describe("GET /users wire contract", () => {
\tit("decodes responseObject array from /users payload", async () => {
\t\tconst response = await request(app).get("/users");
\t\texpect(response.statusCode).toBe(StatusCodes.OK);
\t\texpect(Array.isArray(response.body.responseObject)).toBe(true);
\t\texpect(response.body.responseObject.length).toBe(2);
\t});
});
""",
    )


@branch(
    "work/route-use",
    "Route consumer: supertest calls GET /health-check",
)
def _route_use(root: Path) -> None:
    _write(
        root,
        "src/api/healthCheck/__tests__/healthCheckConsumer.test.ts",
        """import { StatusCodes } from "http-status-codes";
import request from "supertest";

import { app } from "@/server";

describe("GET /health-check consumer", () => {
\tit("expects /health-check to return 200 healthy", async () => {
\t\tconst response = await request(app).get("/health-check");
\t\texpect(response.statusCode).toBe(StatusCodes.OK);
\t\texpect(response.body.success).toBe(true);
\t});
});
""",
    )


@branch(
    "work/route-prefix-use",
    "Route mount prefix consumer: supertest calls GET /users",
)
def _route_prefix_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/__tests__/userMountConsumer.test.ts",
        """import { StatusCodes } from "http-status-codes";
import request from "supertest";

import { app } from "@/server";

describe("GET /users mount prefix consumer", () => {
\tit("calls GET /users under root mount", async () => {
\t\tconst response = await request(app).get("/users");
\t\texpect(response.statusCode).toBe(StatusCodes.OK);
\t\texpect(response.body.responseObject.length).toBe(2);
\t});
});
""",
    )


@branch(
    "work/behav-use",
    "Behaviour direct consumer: calls UserRepository.findByIdAsync(2) expecting Robert@example.com",
)
def _behav_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/userLookup.ts",
        """import { UserRepository } from "@/api/user/userRepository";

export async function getRawUserEmail(id: number): Promise<string | null> {
\tconst repo = new UserRepository();
\tconst user = await repo.findByIdAsync(id);
\treturn user ? user.email : null;
}
""",
    )
    _write(
        root,
        "src/api/user/__tests__/userLookup.test.ts",
        """import { getRawUserEmail } from "@/api/user/userLookup";

describe("getRawUserEmail", () => {
\tit("preserves original casing of Robert@example.com", async () => {
\t\texpect(await getRawUserEmail(2)).toBe("Robert@example.com");
\t});
});
""",
    )


@branch(
    "work/indirect-use",
    "Behaviour indirect consumer: getUserContactEmail -> userService.findById -> UserRepository.findByIdAsync",
)
def _indirect_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/userContact.ts",
        """import { userService } from "@/api/user/userService";

export async function getUserContactEmail(id: number): Promise<string | null> {
\tconst response = await userService.findById(id);
\treturn response.responseObject ? response.responseObject.email : null;
}
""",
    )
    _write(
        root,
        "src/api/user/__tests__/userContact.test.ts",
        """import { getUserContactEmail } from "@/api/user/userContact";

describe("getUserContactEmail", () => {
\tit("preserves exact user email via userService.findById", async () => {
\t\texpect(await getUserContactEmail(2)).toBe("Robert@example.com");
\t});
});
""",
    )


@branch(
    "work/uncertain-use",
    "Scoped uncertainty: dynamic computed dispatch new UserRepository()[methodName](id)",
)
def _uncertain_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/userDynamic.ts",
        """import { UserRepository } from "@/api/user/userRepository";

export async function fetchUserEmailDynamic(
\tid: number,
\tmethodName: "findByIdAsync" = "findByIdAsync",
): Promise<string | null> {
\tconst user = await new UserRepository()[methodName](id);
\treturn user ? user.email : null;
}
""",
    )
    _write(
        root,
        "src/api/user/__tests__/userDynamic.test.ts",
        """import { fetchUserEmailDynamic } from "@/api/user/userDynamic";

describe("fetchUserEmailDynamic", () => {
\tit("fetches user email via computed repository dispatch", async () => {
\t\texpect(await fetchUserEmailDynamic(2)).toBe("Robert@example.com");
\t});
});
""",
    )


@branch(
    "work/explicit-arg",
    "Control explicit arg: calls ServiceResponse.failure with explicit StatusCodes.BAD_REQUEST",
)
def _explicit_arg(root: Path) -> None:
    _write(
        root,
        "src/common/utils/explicitFailure.ts",
        """import { StatusCodes } from "http-status-codes";

import { ServiceResponse } from "@/common/models/serviceResponse";

export function buildExplicitBadRequest(detail: string): ServiceResponse<null> {
\treturn ServiceResponse.failure(detail, null, StatusCodes.BAD_REQUEST);
}
""",
    )
    _write(
        root,
        "src/common/__tests__/explicitFailure.test.ts",
        """import { StatusCodes } from "http-status-codes";

import { buildExplicitBadRequest } from "@/common/utils/explicitFailure";

describe("buildExplicitBadRequest", () => {
\tit("explicitly passes 400 BAD_REQUEST", () => {
\t\tconst res = buildExplicitBadRequest("invalid payload");
\t\texpect(res.statusCode).toBe(StatusCodes.BAD_REQUEST);
\t});
});
""",
    )


@branch(
    "work/additive-use",
    "Control additive optional: reads existing ServiceResponse fields without touching traceId",
)
def _additive_use(root: Path) -> None:
    _write(
        root,
        "src/common/utils/responseSummary.ts",
        """import type { ServiceResponse } from "@/common/models/serviceResponse";

export function summarizeResponse<T>(res: ServiceResponse<T>): string {
\treturn `${res.statusCode}:${res.success}:${res.message}`;
}
""",
    )
    _write(
        root,
        "src/common/__tests__/responseSummary.test.ts",
        """import { ServiceResponse } from "@/common/models/serviceResponse";
import { summarizeResponse } from "@/common/utils/responseSummary";

describe("summarizeResponse", () => {
\tit("formats statusCode, success, and message cleanly", () => {
\t\tconst res = ServiceResponse.success("Ready", { ok: true });
\t\texpect(summarizeResponse(res)).toBe("200:true:Ready");
\t});
});
""",
    )


@branch(
    "work/sibling-route-use",
    "Control sibling route consumer: supertest calls existing GET /users/1 endpoint",
)
def _sibling_route_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/__tests__/userExistingRoute.test.ts",
        """import { StatusCodes } from "http-status-codes";
import request from "supertest";

import { app } from "@/server";

describe("GET /users/1 existing route consumer", () => {
\tit("continues returning Alice cleanly", async () => {
\t\tconst response = await request(app).get("/users/1");
\t\texpect(response.statusCode).toBe(StatusCodes.OK);
\t\texpect(response.body.responseObject.name).toBe("Alice");
\t});
});
""",
    )


@branch(
    "work/unrelated",
    "Control unrelated: adds formatUserBadge helper and unit test in common/utils",
)
def _unrelated(root: Path) -> None:
    _write(
        root,
        "src/common/utils/formatLabel.ts",
        """export function formatUserBadge(name: string, age: number): string {
\treturn `${name} (${age})`;
}
""",
    )
    _write(
        root,
        "src/common/__tests__/formatLabel.test.ts",
        """import { formatUserBadge } from "@/common/utils/formatLabel";

describe("formatUserBadge", () => {
\tit("formats display name with age", () => {
\t\texpect(formatUserBadge("Alice", 42)).toBe("Alice (42)");
\t});
});
""",
    )


# Learned cases: each repeats a clash, a miss or a false alarm recorded in a factory run
# (`learned_from` in oracle.json).
# They come after every older branch, so the older branches keep their timestamps and commit SHAs.


@branch(
    "work/module-move-def",
    "Moved module: common/utils/commonValidation.ts becomes common/validation/rules.ts, importer updated",
)
def _module_move_def(root: Path) -> None:
    source = root / "src/common/utils/commonValidation.ts"
    _write(root, "src/common/validation/rules.ts", source.read_text(encoding="utf-8"))
    source.unlink()
    _edit(root, "src/api/user/userModel.ts", '"@/common/utils/commonValidation"', '"@/common/validation/rules"')


@branch(
    "work/error-text-def",
    "Error text: an unknown user is reported as 'No user has this ID' instead of 'User not found'",
)
def _error_text_def(root: Path) -> None:
    changed = 0
    for path in sorted((root / "src/api/user").rglob("*.ts")):
        content = path.read_text(encoding="utf-8")
        if '"User not found"' in content:
            path.write_text(
                content.replace('"User not found"', '"No user has this ID"'), encoding="utf-8", newline="\n"
            )
            changed += 1
    if changed == 0:
        raise AssertionError('no "User not found" text found')


@branch(
    "work/http-order-def",
    "Behaviour over HTTP: GET /users lists the newest user first",
)
def _http_order_def(root: Path) -> None:
    _edit(
        root,
        "src/api/user/userRepository.ts",
        "\tasync findAllAsync(): Promise<User[]> {\n\t\treturn users;\n\t}",
        "\tasync findAllAsync(): Promise<User[]> {\n\t\treturn [...users].sort((a, b) => b.id - a.id);\n\t}",
    )
    _edit(
        root,
        "src/api/user/__tests__/userRouter.test.ts",
        "compareUsers(users[index] as User, user)",
        "compareUsers([...users].reverse()[index] as User, user)",
    )


@branch(
    "work/same-value-def",
    "Control same value: ServiceResponse.success's default status moves into a named constant",
)
def _same_value_def(root: Path) -> None:
    _edit(
        root,
        "src/common/models/serviceResponse.ts",
        "export class ServiceResponse<T = null> {",
        "const DEFAULT_SUCCESS_STATUS = StatusCodes.OK;\n\nexport class ServiceResponse<T = null> {",
    )
    _edit(
        root,
        "src/common/models/serviceResponse.ts",
        "\tstatic success<T>(message: string, responseObject: T, statusCode: number = StatusCodes.OK) {",
        "\tstatic success<T>(message: string, responseObject: T, statusCode: number = DEFAULT_SUCCESS_STATUS) {",
    )


@branch("work/module-move-use", "Moved module consumer: new code imports commonValidations from its old path")
def _module_move_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/parseUserId.ts",
        """import { commonValidations } from "@/common/utils/commonValidation";

export function parseUserId(raw: string): number {
\treturn commonValidations.id.parse(raw);
}
""",
    )
    _write(
        root,
        "src/api/user/__tests__/parseUserId.test.ts",
        """import { parseUserId } from "@/api/user/parseUserId";

describe("parseUserId", () => {
\tit("turns a numeric string into an ID", () => {
\t\texpect(parseUserId("7")).toBe(7);
\t});
});
""",
    )


@branch("work/error-text-use", "Error text consumer: recognises an unknown user by the message 'User not found'")
def _error_text_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/isUnknownUser.ts",
        """import { userService } from "@/api/user/userService";

export async function isUnknownUser(id: number): Promise<boolean> {
\tconst response = await userService.findById(id);
\treturn response.message === "User not found";
}
""",
    )
    _write(
        root,
        "src/api/user/__tests__/isUnknownUser.test.ts",
        """import { isUnknownUser } from "@/api/user/isUnknownUser";

describe("isUnknownUser", () => {
\tit("is true for an ID nobody has", async () => {
\t\texpect(await isUnknownUser(999)).toBe(true);
\t});
});
""",
    )


@branch("work/http-order-use", "HTTP behaviour consumer: expects GET /users to list Alice, the oldest user, first")
def _http_order_use(root: Path) -> None:
    _write(
        root,
        "src/api/user/__tests__/firstUser.test.ts",
        """import { StatusCodes } from "http-status-codes";
import request from "supertest";

import { app } from "@/server";

describe("GET /users order", () => {
\tit("lists the oldest user first", async () => {
\t\tconst response = await request(app).get("/users");
\t\texpect(response.statusCode).toBe(StatusCodes.OK);
\t\texpect(response.body.responseObject[0].name).toBe("Alice");
\t});
});
""",
    )


@branch("work/same-value-use", "Control same value consumer: relies on ServiceResponse.success answering 200")
def _same_value_use(root: Path) -> None:
    _write(
        root,
        "src/common/utils/acknowledge.ts",
        """import { ServiceResponse } from "@/common/models/serviceResponse";

export function acknowledge(what: string): ServiceResponse<null> {
\treturn ServiceResponse.success(`${what} received`, null);
}
""",
    )
    _write(
        root,
        "src/common/__tests__/acknowledge.test.ts",
        """import { acknowledge } from "@/common/utils/acknowledge";

describe("acknowledge", () => {
\tit("answers 200 with a receipt", () => {
\t\tconst res = acknowledge("Order");
\t\texpect(res.statusCode).toBe(200);
\t\texpect(res.message).toBe("Order received");
\t});
});
""",
    )


def build_branches(repo_root: Path) -> dict[str, str]:
    base = _git(repo_root, "rev-parse", "main")
    if base != EXPECTED_BASE_SHA:
        raise RuntimeError(f"expected base main SHA {EXPECTED_BASE_SHA}, got {base}")

    # Normalize the scratch repo to raw LF blobs even if `main` was checked out under core.autocrlf=true.
    _git(repo_root, "config", "core.autocrlf", "false")
    _git(repo_root, "config", "core.eol", "lf")
    _git(repo_root, "rm", "-rqf", "--ignore-unmatch", ".")
    _git(repo_root, "reset", "-q", "--hard", base)
    _git(repo_root, "clean", "-qfd")

    created: dict[str, str] = {}
    for idx, (name, summary, builder) in enumerate(_BRANCH_BUILDERS):
        _git(repo_root, "checkout", "-q", "-f", "-B", name, base)
        _git(repo_root, "clean", "-qfd")
        builder(repo_root)
        _git(repo_root, "add", "-A", ".")
        ts = 1765000000 + 3600 * (idx + 1)
        _git(
            repo_root,
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            f"{name}: {summary}",
            extra_env={
                "GIT_AUTHOR_DATE": f"{ts} +0000",
                "GIT_COMMITTER_DATE": f"{ts} +0000",
            },
        )
        created[name] = _git(repo_root, "rev-parse", "HEAD")

    _git(repo_root, "checkout", "-q", "main")
    return created


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python make_branches.py <repo_root>", file=sys.stderr)
        return 2
    repo_root = Path(args[0]).resolve()
    created = build_branches(repo_root)
    for name, sha in created.items():
        print(f"{name} {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
