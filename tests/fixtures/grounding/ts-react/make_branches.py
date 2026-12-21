"""Create deterministic grounding branches on top of the ts-react base commit (`4eeac273`)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

EXPECTED_BASE_SHA = "4eeac273cc1fcdc1706b4986df8231e212555351"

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


@branch("work/default-def", "Default: useDisclosure(initial = false -> true) with existing callers preserved")
def _default_def(root: Path) -> None:
    _edit(
        root,
        "src/hooks/use-disclosure.ts",
        "export const useDisclosure = (initial = false) => {",
        "export const useDisclosure = (initial = true) => {",
    )
    for rel, count in (
        ("src/components/ui/dialog/confirmation-dialog/confirmation-dialog.tsx", 1),
        ("src/components/ui/dialog/__tests__/dialog.test.tsx", 1),
        ("src/components/ui/dialog/dialog.stories.tsx", 1),
        ("src/components/ui/drawer/drawer.stories.tsx", 1),
        ("src/components/ui/form/form-drawer.tsx", 1),
        ("src/hooks/__tests__/use-disclosure.test.ts", 3),
    ):
        _edit(root, rel, "useDisclosure()", "useDisclosure(false)", count=count)
    _edit(
        root,
        "src/hooks/__tests__/use-disclosure.test.ts",
        "test('should define initial state', () => {\n"
        "  const { result } = renderHook(() => useDisclosure(true));\n\n"
        "  expect(result.current.isOpen).toBe(true);\n\n"
        "  act(() => {\n"
        "    result.current.toggle();\n"
        "  });\n\n"
        "  expect(result.current.isOpen).toBe(false);\n"
        "});\n",
        "test('should define initial state', () => {\n"
        "  const { result } = renderHook(() => useDisclosure(true));\n\n"
        "  expect(result.current.isOpen).toBe(true);\n\n"
        "  act(() => {\n"
        "    result.current.toggle();\n"
        "  });\n\n"
        "  expect(result.current.isOpen).toBe(false);\n"
        "});\n\n"
        "test('should default initial state to true', () => {\n"
        "  const { result } = renderHook(() => useDisclosure());\n\n"
        "  expect(result.current.isOpen).toBe(true);\n"
        "});\n",
    )


@branch("work/iface-def", "Interface: rename Meta.total -> Meta.totalCount in api.ts and MSW handlers")
def _iface_def(root: Path) -> None:
    _edit(root, "src/types/api.ts", "  total: number;\n", "  totalCount: number;\n")
    _edit(root, "src/testing/mocks/handlers/discussions.ts", "          total,\n", "          totalCount: total,\n")
    _edit(root, "src/testing/mocks/handlers/comments.ts", "          total,\n", "          totalCount: total,\n")


@branch("work/wire-def", "Wire contract: rename MSW discussions meta.total -> meta.totalCount payload key")
def _wire_def(root: Path) -> None:
    _edit(root, "src/testing/mocks/handlers/discussions.ts", "          total,\n", "          totalCount: total,\n")


@branch("work/route-def", "Route contract: move GET /discussions -> /discussion-list")
def _route_def(root: Path) -> None:
    _edit(
        root,
        "src/testing/mocks/handlers/discussions.ts",
        "  http.get(`${env.API_URL}/discussions`, async ({ cookies, request }) => {",
        "  http.get(`${env.API_URL}/discussion-list`, async ({ cookies, request }) => {",
    )
    _edit(
        root,
        "src/features/discussions/api/get-discussions.ts",
        "  return api.get(`/discussions`, {",
        "  return api.get(`/discussion-list`, {",
    )


@branch("work/behav-def", "Behaviour: formatDate switches from long month format to ISO-like YYYY-MM-DD HH:mm")
def _behav_def(root: Path) -> None:
    _edit(
        root,
        "src/utils/format.ts",
        "  dayjs(date).format('MMMM D, YYYY h:mm A');",
        "  dayjs(date).format('YYYY-MM-DD HH:mm');",
    )


@branch("work/indirect-def", "Behaviour indirect: getDiscussions sends limit=5 and handler honours limit")
def _indirect_def(root: Path) -> None:
    _edit(
        root,
        "src/features/discussions/api/get-discussions.ts",
        "      page,\n    },",
        "      page,\n      limit: 5,\n    },",
    )
    _edit(
        root,
        "src/testing/mocks/handlers/discussions.ts",
        "      const page = Number(url.searchParams.get('page') || 1);",
        "      const page = Number(url.searchParams.get('page') || 1);\n"
        "      const limit = Number(url.searchParams.get('limit') || 10);",
    )
    _edit(
        root,
        "src/testing/mocks/handlers/discussions.ts",
        "      const totalPages = Math.ceil(total / 10);",
        "      const totalPages = Math.ceil(total / limit);",
    )
    _edit(
        root,
        "src/testing/mocks/handlers/discussions.ts",
        "          take: 10,\n          skip: 10 * (page - 1),",
        "          take: limit,\n          skip: limit * (page - 1),",
    )


@branch(
    "work/query-def",
    "Query key contract: rename ['discussions'] -> ['discussion-list'] in getDiscussionsQueryOptions",
)
def _query_def(root: Path) -> None:
    _edit(
        root,
        "src/features/discussions/api/get-discussions.ts",
        "    queryKey: page ? ['discussions', { page }] : ['discussions'],",
        "    queryKey: page ? ['discussion-list', { page }] : ['discussion-list'],",
    )


@branch("work/additive-def", "Control additive optional: add optional subtitle?: string to Discussion")
def _additive_def(root: Path) -> None:
    _edit(
        root,
        "src/types/api.ts",
        "export type Discussion = Entity<{\n  title: string;\n  body: string;\n  teamId: string;\n  author: User;\n}>;",
        "export type Discussion = Entity<{\n"
        "  title: string;\n"
        "  body: string;\n"
        "  subtitle?: string;\n"
        "  teamId: string;\n"
        "  author: User;\n"
        "}>;",
    )


@branch("work/sibling-route-def", "Control sibling route: add GET /discussions/stats MSW handler")
def _sibling_route_def(root: Path) -> None:
    _edit(
        root,
        "src/testing/mocks/handlers/discussions.ts",
        "  http.delete(\n"
        "    `${env.API_URL}/discussions/:discussionId`,",
        "  http.get(`${env.API_URL}/discussions/stats`, async () => {\n"
        "    await networkDelay();\n"
        "    return HttpResponse.json({ total: db.discussion.count() });\n"
        "  }),\n\n"
        "  http.delete(\n"
        "    `${env.API_URL}/discussions/:discussionId`,",
    )


@branch("work/default-use", "Default consumer: useDiscussionPreview calls useDisclosure() expecting false")
def _default_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/hooks/use-discussion-preview.ts",
        """import { useDisclosure } from '@/hooks/use-disclosure';

export const useDiscussionPreview = () => useDisclosure();
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/discussion-preview.test.tsx",
        """import { renderHook } from '@testing-library/react';

import { useDiscussionPreview } from '../hooks/use-discussion-preview';

test('discussion preview starts closed', () => {
  const { result } = renderHook(() => useDiscussionPreview());
  expect(result.current.isOpen).toBe(false);
});
""",
    )


@branch("work/iface-use", "Interface consumer: DiscussionTotal reads meta.total via Meta type")
def _iface_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/components/discussion-total.tsx",
        """import * as React from 'react';

import { Meta } from '@/types/api';

import { getDiscussions } from '../api/get-discussions';

export const formatDiscussionTotal = (meta: Meta): string =>
  `Total discussions: ${meta.total}`;

export const DiscussionTotal = () => {
  const [label, setLabel] = React.useState<string | null>(null);

  React.useEffect(() => {
    let active = true;
    void getDiscussions().then((res) => {
      if (active) {
        setLabel(formatDiscussionTotal(res.meta));
      }
    });
    return () => {
      active = false;
    };
  }, []);

  if (label === null) return <p>Loading</p>;

  return <p>{label}</p>;
};
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/discussion-total.test.tsx",
        """import {
  createDiscussion,
  createUser,
  renderApp,
  screen,
} from '@/testing/test-utils';

import { DiscussionTotal } from '../components/discussion-total';

test('shows total discussion count', async () => {
  const user = await createUser();
  for (let i = 0; i < 2; i++) {
    await createDiscussion({ teamId: user.teamId, authorId: user.id });
  }
  await renderApp(<DiscussionTotal />, { user });
  expect(await screen.findByText('Total discussions: 2')).toBeInTheDocument();
});
""",
    )


@branch("work/wire-use", "Wire consumer: getDiscussionTotal decodes meta.total from GET /discussions payload")
def _wire_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/api/get-discussion-total.ts",
        """import { api } from '@/lib/api-client';

type DiscussionsWireResponse = {
  meta: {
    total: number;
  };
};

const fetchDiscussionsWire = (): Promise<DiscussionsWireResponse> => {
  return api.get('/discussions');
};

export const getDiscussionTotal = async (): Promise<number> => {
  const response = await fetchDiscussionsWire();
  return response.meta.total;
};
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/discussion-wire-total.test.ts",
        """import {
  createDiscussion,
  createUser,
  loginAsUser,
} from '@/testing/test-utils';

import { getDiscussionTotal } from '../api/get-discussion-total';

test('decodes meta.total from discussions wire payload', async () => {
  const user = await createUser();
  await loginAsUser(user);
  for (let i = 0; i < 2; i++) {
    await createDiscussion({ teamId: user.teamId, authorId: user.id });
  }
  expect(await getDiscussionTotal()).toBe(2);
});
""",
    )


@branch("work/route-use", "Route consumer: countDiscussions calls GET /discussions via api client")
def _route_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/api/count-discussions.ts",
        """import { api } from '@/lib/api-client';
import { Discussion, Meta } from '@/types/api';

const fetchDiscussionsList = (): Promise<{
  data: Discussion[];
  meta: Meta;
}> => {
  return api.get('/discussions');
};

export const countDiscussions = async (): Promise<number> => {
  const response = await fetchDiscussionsList();
  return response.meta.total;
};
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/count-discussions.test.ts",
        """import {
  createDiscussion,
  createUser,
  loginAsUser,
} from '@/testing/test-utils';

import { countDiscussions } from '../api/count-discussions';

test('counts discussions from GET /discussions', async () => {
  const user = await createUser();
  await loginAsUser(user);
  for (let i = 0; i < 2; i++) {
    await createDiscussion({ teamId: user.teamId, authorId: user.id });
  }
  expect(await countDiscussions()).toBe(2);
});
""",
    )


@branch("work/behav-use", "Behaviour direct consumer: formatCreatedLabel formats timestamp via formatDate")
def _behav_use(root: Path) -> None:
    _write(
        root,
        "src/utils/format-label.ts",
        """import { formatDate } from './format';

export const formatCreatedLabel = (timestamp: number): string =>
  `Created ${formatDate(timestamp)}`;
""",
    )
    _write(
        root,
        "src/utils/__tests__/format-label.test.ts",
        """import { formatCreatedLabel } from '../format-label';

test('formats created label with full month name', () => {
  const noon = new Date(2024, 5, 15, 12, 0, 0).getTime();
  expect(formatCreatedLabel(noon)).toBe('Created June 15, 2024 12:00 PM');
});
""",
    )


@branch(
    "work/indirect-use",
    "Behaviour indirect consumer: DiscussionCount -> useDiscussions -> getDiscussionsQueryOptions -> getDiscussions",
)
def _indirect_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/components/discussion-count.tsx",
        """import { useDiscussions } from '../api/get-discussions';

export const DiscussionCount = () => {
  const discussionsQuery = useDiscussions({});

  if (!discussionsQuery.data) return <p>Loading</p>;

  return (
    <p>
      {discussionsQuery.data.data.length} shown of{' '}
      {discussionsQuery.data.meta.total}
    </p>
  );
};
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/discussion-count.test.tsx",
        """import {
  createDiscussion,
  createUser,
  renderApp,
  screen,
} from '@/testing/test-utils';

import { DiscussionCount } from '../components/discussion-count';

test('shows how many discussions the first page holds', async () => {
  const user = await createUser();
  for (let i = 0; i < 12; i++) {
    await createDiscussion({ teamId: user.teamId, authorId: user.id });
  }
  await renderApp(<DiscussionCount />, { user });
  expect(await screen.findByText('10 shown of 12')).toBeInTheDocument();
});
""",
    )


@branch("work/uncertain-use", "Scoped uncertainty: computed hook lookup disclosure[name]() against useDisclosure")
def _uncertain_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/hooks/use-dynamic-preview.ts",
        """import * as disclosure from '@/hooks/use-disclosure';

export const useDynamicPreview = (
  name: keyof typeof disclosure = 'useDisclosure',
) => {
  const useSelectedDisclosure = disclosure[name];
  return useSelectedDisclosure();
};
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/dynamic-preview.test.tsx",
        """import { renderHook } from '@testing-library/react';

import { useDynamicPreview } from '../hooks/use-dynamic-preview';

test('dynamic preview starts closed', () => {
  const { result } = renderHook(() => useDynamicPreview());
  expect(result.current.isOpen).toBe(false);
});
""",
    )


@branch("work/query-use", "Query key consumer: refreshDiscussions invalidates ['discussions'] cache key")
def _query_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/api/refresh-discussions.ts",
        """import { QueryClient } from '@tanstack/react-query';

export const refreshDiscussions = (queryClient: QueryClient) =>
  queryClient.invalidateQueries({ queryKey: ['discussions'] });
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/refresh-discussions.test.ts",
        """import { QueryClient } from '@tanstack/react-query';

import { getDiscussionsQueryOptions } from '../api/get-discussions';
import { refreshDiscussions } from '../api/refresh-discussions';

test('refresh marks the discussion list stale', async () => {
  const queryClient = new QueryClient();
  const key = getDiscussionsQueryOptions().queryKey;
  try {
    queryClient.setQueryData(key, {
      data: [],
      meta: { page: 1, total: 0, totalPages: 1 },
    });
    await refreshDiscussions(queryClient);
    expect(queryClient.getQueryState(key)?.isInvalidated).toBe(true);
  } finally {
    queryClient.clear();
  }
});
""",
    )


@branch("work/explicit-arg", "Control explicit arg: useExplicitPreview calls useDisclosure(false)")
def _explicit_arg(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/hooks/use-explicit-preview.ts",
        """import { useDisclosure } from '@/hooks/use-disclosure';

export const useExplicitPreview = () => useDisclosure(false);
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/explicit-preview.test.tsx",
        """import { renderHook } from '@testing-library/react';

import { useExplicitPreview } from '../hooks/use-explicit-preview';

test('explicit discussion preview starts closed', () => {
  const { result } = renderHook(() => useExplicitPreview());
  expect(result.current.isOpen).toBe(false);
});
""",
    )


@branch("work/additive-use", "Control additive optional: reads Discussion.title and body without subtitle")
def _additive_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/components/discussion-title-badge.tsx",
        """import { Discussion } from '@/types/api';

export const formatDiscussionSummary = (discussion: Discussion): string =>
  `${discussion.title}: ${discussion.body}`;

export const DiscussionTitleBadge = ({
  discussion,
}: {
  discussion: Discussion;
}) => <p>{formatDiscussionSummary(discussion)}</p>;
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/discussion-title-badge.test.tsx",
        """import { rtlRender, screen } from '@/testing/test-utils';
import { Discussion } from '@/types/api';

import { DiscussionTitleBadge } from '../components/discussion-title-badge';

test('renders discussion title and body without optional subtitle', () => {
  const discussion: Discussion = {
    id: 'disc-1',
    createdAt: 1700000000000,
    title: 'Roadmap',
    body: 'First milestone',
    teamId: 'team-1',
    author: {
      id: 'user-1',
      createdAt: 1700000000000,
      firstName: 'Ada',
      lastName: 'Lovelace',
      email: 'ada@example.com',
      role: 'ADMIN',
      teamId: 'team-1',
      bio: 'Engineer',
    },
  };
  rtlRender(<DiscussionTitleBadge discussion={discussion} />);
  expect(screen.getByText('Roadmap: First milestone')).toBeInTheDocument();
});
""",
    )


@branch("work/sibling-route-use", "Control sibling route consumer: calls existing GET /discussions endpoint")
def _sibling_route_use(root: Path) -> None:
    _write(
        root,
        "src/features/discussions/api/fetch-discussions-page.ts",
        """import { api } from '@/lib/api-client';
import { Discussion, Meta } from '@/types/api';

export const fetchDiscussionsPage = (
  page = 1,
): Promise<{
  data: Discussion[];
  meta: Meta;
}> => {
  return api.get('/discussions', {
    params: { page },
  });
};
""",
    )
    _write(
        root,
        "src/features/discussions/__tests__/fetch-discussions-page.test.ts",
        """import {
  createDiscussion,
  createUser,
  loginAsUser,
} from '@/testing/test-utils';

import { fetchDiscussionsPage } from '../api/fetch-discussions-page';

test('fetches existing GET /discussions route', async () => {
  const user = await createUser();
  await loginAsUser(user);
  await createDiscussion({ teamId: user.teamId, authorId: user.id });
  const result = await fetchDiscussionsPage(1);
  expect(result.data).toHaveLength(1);
});
""",
    )


@branch("work/unrelated", "Control unrelated: update Head defaultTitle to Bulletproof Discussions")
def _unrelated(root: Path) -> None:
    _edit(
        root,
        "src/components/seo/head.tsx",
        'defaultTitle="Bulletproof React"',
        'defaultTitle="Bulletproof Discussions"',
    )
    _edit(
        root,
        "src/components/seo/__tests__/head.test.tsx",
        "  expect(metaDescription?.getAttribute('content')).toEqual(description);\n});\n",
        "  expect(metaDescription?.getAttribute('content')).toEqual(description);\n"
        "});\n\n"
        "test('uses updated default title when title prop is omitted', async () => {\n"
        "  render(<Head />);\n"
        "  await waitFor(() =>\n"
        "    expect(document.title).toEqual('Bulletproof Discussions'),\n"
        "  );\n"
        "});\n",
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
