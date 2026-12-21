"""TypeScript HTTP JSON `wire_field` contracts (MSW + Express producers; fetch/axios/supertest consumers)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters.typescript import TypeScriptAdapter
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.ir import Interaction

_TSCONFIG = """{
  "compilerOptions": {"target": "ESNext", "module": "ESNext", "moduleResolution": "Bundler", "strict": true,
                      "noEmit": true, "esModuleInterop": true},
  "include": ["src"]
}
"""


@pytest.fixture(autouse=True)
def _ts_lib() -> None:
    lib = os.environ.get("RUNG_TS_LIB", "")
    if not lib or not Path(lib).expanduser().is_dir():
        pytest.skip("set RUNG_TS_LIB to a TypeScript package for the TypeScript wire contract tests")


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        **(env or {}),
    }
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=True,
        env=merged,
    ).stdout.strip()


def _commit(root: Path, files: dict[str, str], message: str, ts: int) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "--", *sorted(files))
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-qm", message, env=stamp)
    return _git(root, "rev-parse", "HEAD")


def _pair(tmp_path: Path, base: dict[str, str], a: dict[str, str], b: dict[str, str]) -> list[Interaction]:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    base_sha = _commit(root, base, "base", 1_700_000_000)
    _git(root, "checkout", "-q", "-b", "work/a", base_sha)
    a_sha = _commit(root, a, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/b", base_sha)
    b_sha = _commit(root, b, "b", 1_700_000_200)
    with TypeScriptAdapter(root) as adapter:
        g0, ga, gb = (adapter.extract(root, s) for s in (base_sha, a_sha, b_sha))
    da = compute_delta("work/a", g0, ga, sorted(a))
    db = compute_delta("work/b", g0, gb, sorted(b))
    return compare_deltas("work/a", da, "work/b", db)


# --- MSW + intercepted axios client (ts-react pattern) ------------------------------------------------

_MSW_HANDLERS = """import { HttpResponse, http } from 'msw';

const env = { API_URL: 'http://localhost:3000' };

export const handlers = [
  http.get(`${env.API_URL}/discussions`, async () => {
    const page = 1;
    const total = 2;
    const totalPages = 1;
    return HttpResponse.json({
      data: [],
      meta: {
        page,
        total,
        totalPages,
      },
    });
  }),
  http.get(`${env.API_URL}/comments`, async () => {
    return HttpResponse.json({
      data: [],
      meta: { total: 5 },
    });
  }),
];
"""

_API_CLIENT = """import Axios from 'axios';

const env = { API_URL: 'http://localhost:3000' };

export const api = Axios.create({ baseURL: env.API_URL });
api.interceptors.response.use((response: any) => response.data);
"""

_MSW_BASE = {
    "package.json": '{"name": "web", "private": true}\n',
    "tsconfig.json": _TSCONFIG,
    "src/lib/api-client.ts": _API_CLIENT,
    "src/mocks/handlers.ts": _MSW_HANDLERS,
}


def test_msw_wire_field_rename_collides_with_wrapper_consumer_and_clears_controls(tmp_path: Path) -> None:
    a = {"src/mocks/handlers.ts": _MSW_HANDLERS.replace("        total,\n", "        totalCount: total,\n")}

    # Positive catch: 1-hop wrapper returning api.get('/discussions') + response.meta.total read.
    consumer = (
        "import { api } from '../lib/api-client';\n\n"
        "type WireResp = { meta: { total: number } };\n"
        "const fetchWire = (): Promise<WireResp> => {\n  return api.get('/discussions');\n};\n\n"
        "export const getTotal = async (): Promise<number> => {\n"
        "  const response = await fetchWire();\n"
        "  return response.meta.total;\n"
        "};\n"
    )
    hits = _pair(tmp_path / "hit", _MSW_BASE, a, {"src/features/total.ts": consumer})
    assert ("contract", "wire_field:http:app:GET/discussions:meta/total") in {(h.kind, h.target) for h in hits}

    # Negative control: consumer reading untouched sibling field meta.page stays clear.
    sibling_field = consumer.replace("total: number", "page: number").replace(
        "response.meta.total", "response.meta.page"
    )
    assert _pair(tmp_path / "sibling_field", _MSW_BASE, a, {"src/features/page.ts": sibling_field}) == []

    # Negative control: consumer reading meta.total on a DIFFERENT route (/comments) stays clear.
    other_route = consumer.replace("'/discussions'", "'/comments'")
    assert _pair(tmp_path / "other_route", _MSW_BASE, a, {"src/features/comments.ts": other_route}) == []

    # Negative control: fallback consumer stays clear.
    fallback = consumer.replace("return response.meta.total;", "return response.meta?.total ?? 0;")
    assert _pair(tmp_path / "fallback", _MSW_BASE, a, {"src/features/fb.ts": fallback}) == []


# --- Express res.send/res.json + supertest (ts-express pattern) ---------------------------------------

_SERVICE_RESP = """export class ServiceResponse<T = null> {
  readonly success: boolean;
  readonly message: string;
  readonly responseObject: T;
  readonly statusCode: number;

  constructor(success: boolean, message: string, responseObject: T, statusCode: number) {
    this.success = success;
    this.message = message;
    this.responseObject = responseObject;
    this.statusCode = statusCode;
  }
}
"""

_USER_CONTROLLER = """import { ServiceResponse } from './serviceResponse';

class UserController {
  public getUsers = async (_req: any, res: any) => {
    const serviceResponse = new ServiceResponse(true, 'ok', [{ id: 1 }], 200);
    res.status(serviceResponse.statusCode).send(serviceResponse);
  };

  public getUser = async (_req: any, res: any) => {
    const serviceResponse = new ServiceResponse(true, 'ok', { id: 1 }, 200);
    res.status(serviceResponse.statusCode).send(serviceResponse);
  };
}

export const userController = new UserController();
"""

_USER_ROUTER = """import express from 'express';
import { userController } from './userController';

export const userRouter = express.Router();
userRouter.get('/', userController.getUsers);
userRouter.get('/:id', userController.getUser);
"""

_SERVER = """import express from 'express';
import { userRouter } from './userRouter';

export const app = express();
app.use('/users', userRouter);
"""

_EXPRESS_BASE = {
    "package.json": '{"name": "api", "private": true}\n',
    "tsconfig.json": _TSCONFIG,
    "src/serviceResponse.ts": _SERVICE_RESP,
    "src/userController.ts": _USER_CONTROLLER,
    "src/userRouter.ts": _USER_ROUTER,
    "src/server.ts": _SERVER,
}


def test_express_wire_field_rename_collides_with_supertest_and_clears_controls(tmp_path: Path) -> None:
    a = {
        "src/userController.ts": _USER_CONTROLLER.replace(
            "    res.status(serviceResponse.statusCode).send(serviceResponse);\n  };\n\n  public getUser",
            "    res.status(serviceResponse.statusCode).json({\n"
            "      success: serviceResponse.success,\n"
            "      message: serviceResponse.message,\n"
            "      items: serviceResponse.responseObject,\n"
            "      statusCode: serviceResponse.statusCode,\n"
            "    });\n  };\n\n  public getUser",
        )
    }

    # Positive catch: supertest GET /users reading response.body.responseObject.
    consumer = (
        "import request from 'supertest';\nimport { app } from '../server';\n\n"
        "export async function check() {\n"
        "  const response = await request(app).get('/users');\n"
        "  return response.body.responseObject.length;\n"
        "}\n"
    )
    hits = _pair(tmp_path / "hit", _EXPRESS_BASE, a, {"src/__tests__/wire.test.ts": consumer})
    assert ("contract", "wire_field:http:app:GET/users:responseObject") in {(h.kind, h.target) for h in hits}

    # Positive catch: destructured body alias.
    destructured = (
        "import request from 'supertest';\nimport { app } from '../server';\n\n"
        "export async function check() {\n"
        "  const response = await request(app).get('/users');\n"
        "  const { responseObject } = response.body;\n"
        "  return responseObject;\n"
        "}\n"
    )
    hits_d = _pair(tmp_path / "destructured", _EXPRESS_BASE, a, {"src/__tests__/d.test.ts": destructured})
    assert ("contract", "wire_field:http:app:GET/users:responseObject") in {(h.kind, h.target) for h in hits_d}

    # Negative control: supertest GET /users reading unchanged field response.body.success stays clear.
    unchanged_field = consumer.replace("response.body.responseObject.length", "response.body.success")
    assert _pair(tmp_path / "unchanged", _EXPRESS_BASE, a, {"src/__tests__/ok.test.ts": unchanged_field}) == []

    # Negative control: supertest GET /users/1 reading response.body.responseObject stays clear (different route).
    other_route = consumer.replace("'/users'", "'/users/1'")
    assert _pair(tmp_path / "other_route", _EXPRESS_BASE, a, {"src/__tests__/other.test.ts": other_route}) == []

    # Negative control: fallback consumer stays clear.
    fallback = consumer.replace(
        "return response.body.responseObject.length;",
        "return (response.body.responseObject ?? []).length;",
    )
    assert _pair(tmp_path / "fallback", _EXPRESS_BASE, a, {"src/__tests__/fb.test.ts": fallback}) == []


def test_fetch_and_raw_axios_wire_reads_collide_with_express_json_rename(tmp_path: Path) -> None:
    a = {
        "src/userController.ts": _USER_CONTROLLER.replace(
            "    res.status(serviceResponse.statusCode).send(serviceResponse);\n  };\n\n  public getUser",
            "    res.status(serviceResponse.statusCode).json({\n"
            "      success: serviceResponse.success,\n"
            "      items: serviceResponse.responseObject,\n"
            "    });\n  };\n\n  public getUser",
        )
    }
    fetch_client = (
        "export async function loadUsers() {\n"
        "  const res = await fetch('/users');\n"
        "  const payload = await res.json();\n"
        "  return payload.responseObject;\n"
        "}\n"
    )
    hits_f = _pair(tmp_path / "fetch", _EXPRESS_BASE, a, {"src/client/fetch.ts": fetch_client})
    assert ("contract", "wire_field:http:app:GET/users:responseObject") in {(h.kind, h.target) for h in hits_f}

    axios_client = (
        "import axios from 'axios';\n\n"
        "export async function loadUsers() {\n"
        "  const res = await axios.get('/users');\n"
        "  return res.data.responseObject;\n"
        "}\n"
    )
    hits_ax = _pair(tmp_path / "axios", _EXPRESS_BASE, a, {"src/client/axios.ts": axios_client})
    assert ("contract", "wire_field:http:app:GET/users:responseObject") in {(h.kind, h.target) for h in hits_ax}
