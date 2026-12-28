"""Create deterministic grounding branches on top of the go-gin base commit (`2a0a1f23`)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

EXPECTED_BASE_SHA = "2a0a1f23cdabb98ee0afbe9c2019aeb9b404acfe"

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


@branch("work/default-def", "Default: FindManyArticle fallback page size 20 -> 10")
def _default_def(root: Path) -> None:
    _edit(
        root,
        "articles/models.go",
        "\n\n\tlimit_int, errLimit := strconv.Atoi(limit)\n\tif errLimit != nil {\n\t\tlimit_int = 20\n",
        "\n\n\tlimit_int, errLimit := strconv.Atoi(limit)\n\tif errLimit != nil {\n\t\tlimit_int = 10\n",
    )


@branch("work/default-use", "Default consumer: LatestArticles passes an empty limit; expects 15 of 15")
def _default_use(root: Path) -> None:
    _write(
        root,
        "articles/latest.go",
        """package articles

// LatestArticles returns the first page of articles at the default page size.
func LatestArticles() ([]ArticleModel, int, error) {
	return FindManyArticle("", "", "", "", "")
}
""",
    )
    _write(
        root,
        "articles/latest_test.go",
        """package articles

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLatestArticlesUsesDefaultPageSize(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	for i := 0; i < 15; i++ {
		createArticleWithUser(fmt.Sprintf("Latest %d", i), fmt.Sprintf("latest-%d", i))
	}
	models, count, err := LatestArticles()
	asserts.NoError(err)
	asserts.Equal(15, count)
	asserts.Len(models, 15, "a page of 15 articles fits in the default page size")
}
""",
    )


@branch("work/explicit-arg", "Control explicit arg: RecentArticles passes an explicit limit")
def _explicit_arg(root: Path) -> None:
    _write(
        root,
        "articles/recent.go",
        """package articles

import "strconv"

// RecentArticles returns at most n articles.
func RecentArticles(n int) ([]ArticleModel, int, error) {
	return FindManyArticle("", "", strconv.Itoa(n), "0", "")
}
""",
    )
    _write(
        root,
        "articles/recent_test.go",
        """package articles

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestRecentArticlesHonoursLimit(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	for i := 0; i < 3; i++ {
		createArticleWithUser(fmt.Sprintf("Recent %d", i), fmt.Sprintf("recent-%d", i))
	}
	models, _, err := RecentArticles(2)
	asserts.NoError(err)
	asserts.Len(models, 2)
}
""",
    )


@branch("work/iface-def", "Interface: BatchGetFavoriteCounts returns (map[uint]uint, error)")
def _iface_def(root: Path) -> None:
    _edit(
        root,
        "articles/models.go",
        "func BatchGetFavoriteCounts(articleIDs []uint) map[uint]uint {",
        "func BatchGetFavoriteCounts(articleIDs []uint) (map[uint]uint, error) {",
    )
    _edit(root, "articles/models.go", "\t\treturn make(map[uint]uint)\n", "\t\treturn make(map[uint]uint), nil\n")
    _edit(
        root,
        "articles/models.go",
        """\tvar results []result
\tdb.Model(&FavoriteModel{}).
\t\tSelect("favorite_id, COUNT(*) as count").
\t\tWhere("favorite_id IN ?", articleIDs).
\t\tGroup("favorite_id").
\t\tFind(&results)
""",
        """\tvar results []result
\terr := db.Model(&FavoriteModel{}).
\t\tSelect("favorite_id, COUNT(*) as count").
\t\tWhere("favorite_id IN ?", articleIDs).
\t\tGroup("favorite_id").
\t\tFind(&results).Error
\tif err != nil {
\t\treturn nil, err
\t}
""",
    )
    _edit(
        root,
        "articles/models.go",
        "\t\tcountMap[r.FavoriteID] = r.Count\n\t}\n\treturn countMap\n}",
        "\t\tcountMap[r.FavoriteID] = r.Count\n\t}\n\treturn countMap, nil\n}",
    )
    _edit(
        root,
        "articles/serializers.go",
        "\tfavoriteCounts := BatchGetFavoriteCounts(articleIDs)\n",
        "\tfavoriteCounts, _ := BatchGetFavoriteCounts(articleIDs)\n",
    )
    _edit(
        root,
        "articles/unit_test.go",
        "\tcounts := BatchGetFavoriteCounts(nil)\n",
        "\tcounts, err := BatchGetFavoriteCounts(nil)\n\tasserts.NoError(err)\n",
    )


@branch("work/iface-use", "Interface consumer: TotalFavorites calls BatchGetFavoriteCounts with single return")
def _iface_use(root: Path) -> None:
    _write(
        root,
        "articles/stats.go",
        """package articles

// TotalFavorites sums the favorite counts of the given articles.
func TotalFavorites(articleIDs []uint) uint {
	var total uint
	for _, n := range BatchGetFavoriteCounts(articleIDs) {
		total += n
	}
	return total
}
""",
    )
    _write(
        root,
        "articles/stats_test.go",
        """package articles

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestTotalFavoritesOfNoArticlesIsZero(t *testing.T) {
	assert.Equal(t, uint(0), TotalFavorites(nil))
}
""",
    )


@branch("work/wire-def", "Wire contract: JSON tag favoritesCount -> favorites_count")
def _wire_def(root: Path) -> None:
    _edit(root, "articles/serializers.go", '`json:"favoritesCount"`', '`json:"favorites_count"`', count=2)
    _edit(root, "articles/unit_test.go", '`"favoritesCount":1`', '`"favorites_count":1`')
    _edit(root, "articles/unit_test.go", '`"favoritesCount":0`', '`"favorites_count":0`')


@branch("work/wire-use", "Wire consumer: decodes article.favoritesCount from create response")
def _wire_use(root: Path) -> None:
    _write(
        root,
        "articles/favorites_count_test.go",
        """package articles

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gothinkster/golang-gin-realworld-example-app/common"
	"github.com/stretchr/testify/assert"
)

func TestNewArticleStartsWithZeroFavorites(t *testing.T) {
	asserts := assert.New(t)
	r := setupRouter()
	user := createTestUser()
	body := `{"article":{"title":"Fav count","description":"d","body":"b"}}`
	req, _ := http.NewRequest("POST", "/api/articles", bytes.NewBufferString(body))
	req.Header.Set("Content-Type", "application/json")
	common.HeaderTokenMock(req, user.ID)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	asserts.Equal(http.StatusCreated, w.Code)

	var resp struct {
		Article struct {
			FavoritesCount *uint `json:"favoritesCount"`
		} `json:"article"`
	}
	asserts.NoError(json.Unmarshal(w.Body.Bytes(), &resp))
	if asserts.NotNil(resp.Article.FavoritesCount, "favoritesCount must be present") {
		asserts.Equal(uint(0), *resp.Article.FavoritesCount)
	}
}
""",
    )


@branch("work/route-def", "Route contract: move /api/tags -> /api/tag-list")
def _route_def(root: Path) -> None:
    _edit(
        root,
        "hello.go",
        'articles.TagsAnonymousRegister(v1.Group("/tags"))',
        'articles.TagsAnonymousRegister(v1.Group("/tag-list"))',
    )
    _edit(
        root,
        "articles/unit_test.go",
        'TagsAnonymousRegister(v1.Group("/tags"))',
        'TagsAnonymousRegister(v1.Group("/tag-list"))',
    )
    _edit(
        root,
        "articles/unit_test.go",
        'TagsAnonymousRegister(r.Group("/api/tags"))',
        'TagsAnonymousRegister(r.Group("/api/tag-list"))',
    )
    _edit(root, "articles/unit_test.go", '"/api/tags/",', '"/api/tag-list/",')
    _edit(
        root,
        "articles/unit_test.go",
        'http.NewRequest("GET", "/api/tags", nil)',
        'http.NewRequest("GET", "/api/tag-list", nil)',
        count=2,
    )


@branch("work/route-use", "Route consumer: calls GET /api/tags")
def _route_use(root: Path) -> None:
    _write(
        root,
        "articles/tags_endpoint_test.go",
        """package articles

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestTagListEndpointReturnsTagsArray(t *testing.T) {
	asserts := assert.New(t)
	r := setupRouter()
	req, _ := http.NewRequest("GET", "/api/tags", nil)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	asserts.Equal(http.StatusOK, w.Code)
	var resp struct {
		Tags []string `json:"tags"`
	}
	asserts.NoError(json.Unmarshal(w.Body.Bytes(), &resp))
	asserts.NotNil(resp.Tags)
}
""",
    )


@branch("work/uncertain-use", "Scoped uncertainty: dynamic request URL via helper without static slash")
def _uncertain_use(root: Path) -> None:
    _write(
        root,
        "articles/tags_dynamic_test.go",
        """package articles

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
)

func tagsEndpointPath(prefix, resource string) string {
	return prefix + resource
}

func TestDynamicTagsEndpointReturnsTagsArray(t *testing.T) {
	asserts := assert.New(t)
	r := setupRouter()
	req := httptest.NewRequest("GET", tagsEndpointPath("/api", "/tags"), nil)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	asserts.Equal(http.StatusOK, w.Code)
	var resp struct {
		Tags []string `json:"tags"`
	}
	asserts.NoError(json.Unmarshal(w.Body.Bytes(), &resp))
	asserts.NotNil(resp.Tags)
}
""",
    )


@branch("work/behav-def", "Behaviour: makeUniqueSlug duplicate numbering -2 -> -1")
def _behav_def(root: Path) -> None:
    _edit(root, "articles/models.go", "\tfor suffix := 2; ; suffix++ {", "\tfor suffix := 1; ; suffix++ {")
    _edit(
        root,
        "articles/models.go",
        "// makeUniqueSlug returns baseSlug, or baseSlug-N for the smallest N that does",
        "// makeUniqueSlug returns baseSlug, or baseSlug-N (N >= 1) for the smallest N that does",
    )
    _edit(
        root,
        "articles/unit_test.go",
        'asserts.Equal(first+"-2", slugOf(w), "second article should get a suffixed slug")',
        'asserts.Equal(first+"-1", slugOf(w), "second article should get a suffixed slug")',
    )
    _edit(
        root,
        "articles/unit_test.go",
        'asserts.Contains(w.Body.String(), fmt.Sprintf(`"slug":"%s-2"`, slugA))',
        'asserts.Contains(w.Body.String(), fmt.Sprintf(`"slug":"%s-1"`, slugA))',
    )


@branch("work/behav-use", "Behaviour direct consumer: asserts third duplicate slug gets -3")
def _behav_use(root: Path) -> None:
    _write(
        root,
        "articles/slug_test.go",
        """package articles

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestThirdDuplicateSlugIsNumberedThree(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	createArticleWithUser("Dup", "dup-title")
	createArticleWithUser("Dup 2", "dup-title-2")
	asserts.Equal("dup-title-3", makeUniqueSlug("dup-title"))
}
""",
    )


@branch("work/indirect-use", "Behaviour indirect consumer: calls ArticleCreate handler which calls makeUniqueSlug")
def _indirect_use(root: Path) -> None:
    _write(
        root,
        "articles/indirect_slug_test.go",
        """package articles

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
)

func TestArticleCreateIndirectlyAssignsSecondDuplicateSlug(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	_, user := createArticleWithUser("Indirect Dup", "indirect-dup")

	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	body := `{"article":{"title":"Indirect Dup","description":"desc","body":"body"}}`
	c.Request, _ = http.NewRequest("POST", "/api/articles", bytes.NewBufferString(body))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Set("my_user_model", user)

	ArticleCreate(c)
	asserts.Equal(http.StatusCreated, w.Code)

	var resp struct {
		Article struct {
			Slug string `json:"slug"`
		} `json:"article"`
	}
	asserts.NoError(json.Unmarshal(w.Body.Bytes(), &resp))
	asserts.Equal("indirect-dup-2", resp.Article.Slug)
}
""",
    )


@branch("work/additive-def", "Additive optional: adds optional Subtitle field and Summary method on ArticleModel")
def _additive_def(root: Path) -> None:
    _edit(
        root,
        "articles/models.go",
        '\tComments    []CommentModel `gorm:"ForeignKey:ArticleID"`\n}',
        '\tComments    []CommentModel `gorm:"ForeignKey:ArticleID"`\n'
        '\tSubtitle    string         `gorm:"default:\'\'"`\n}',
    )
    _edit(
        root,
        "articles/models.go",
        "func DeleteCommentModel(condition interface{}) error {\n"
        "\tdb := common.GetDB()\n"
        "\terr := db.Where(condition).Delete(&CommentModel{}).Error\n"
        "\treturn err\n"
        "}\n",
        """func DeleteCommentModel(condition interface{}) error {
	db := common.GetDB()
	err := db.Where(condition).Delete(&CommentModel{}).Error
	return err
}

// Summary returns the article description for preview cards.
func (article ArticleModel) Summary() string {
	return article.Description
}
""",
    )


@branch("work/additive-use", "Control additive optional: constructs ArticleModel via keyed literal without Subtitle")
def _additive_use(root: Path) -> None:
    _write(
        root,
        "articles/additive_test.go",
        """package articles

import (
	"fmt"
	"testing"

	"github.com/gothinkster/golang-gin-realworld-example-app/common"
	"github.com/stretchr/testify/assert"
)

func TestKeyedArticleModelConstructsCleanly(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	user := createTestUser()
	author := GetArticleUserModel(user)
	slug := fmt.Sprintf("additive-safe-%d", common.RandInt())
	article := ArticleModel{
		Slug:        slug,
		Title:       "Additive Safe Article",
		Description: "Keyed construction",
		Body:        "Body text",
		Author:      author,
		AuthorID:    author.ID,
	}
	asserts.NoError(SaveOne(&article))
	loaded, err := FindOneArticle(&ArticleModel{Slug: slug})
	asserts.NoError(err)
	asserts.Equal("Additive Safe Article", loaded.Title)
}
""",
    )


@branch("work/sibling-route-def", "Control sibling route: adds GET /api/articles/health in articles/routers.go")
def _sibling_route_def(root: Path) -> None:
    _edit(
        root,
        "articles/routers.go",
        'func ArticlesRegister(router *gin.RouterGroup) {\n\trouter.GET("/feed", ArticleFeed)',
        'func ArticlesRegister(router *gin.RouterGroup) {\n'
        '\trouter.GET("/health", ArticleHealth)\n'
        '\trouter.GET("/feed", ArticleFeed)',
    )
    _edit(
        root,
        "articles/routers.go",
        '\tserializer := TagsSerializer{c, tagModels}\n'
        '\tc.JSON(http.StatusOK, gin.H{"tags": serializer.Response()})\n}\n',
        """\tserializer := TagsSerializer{c, tagModels}
\tc.JSON(http.StatusOK, gin.H{"tags": serializer.Response()})
}

func ArticleHealth(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{"status": "ok"})
}
""",
    )


@branch(
    "work/sibling-route-use",
    "Control sibling route consumer: mounts ArticlesRegister and calls GET /api/articles/feed",
)
def _sibling_route_use(root: Path) -> None:
    _write(
        root,
        "articles/articles_feed_endpoint_test.go",
        """package articles

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/gothinkster/golang-gin-realworld-example-app/common"
	"github.com/gothinkster/golang-gin-realworld-example-app/users"
	"github.com/stretchr/testify/assert"
)

func TestArticlesFeedExistingRouteReturnsOK(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	user := createTestUser()

	r := gin.New()
	v1 := r.Group("/api")
	v1.Use(users.AuthMiddleware(true))
	ArticlesRegister(v1.Group("/articles"))

	req, _ := http.NewRequest("GET", "/api/articles/feed", nil)
	common.HeaderTokenMock(req, user.ID)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	asserts.Equal(http.StatusOK, w.Code)

	var resp struct {
		ArticlesCount int `json:"articlesCount"`
	}
	asserts.NoError(json.Unmarshal(w.Body.Bytes(), &resp))
	asserts.Equal(0, resp.ArticlesCount)
}
""",
    )


@branch("work/unrelated", "Control unrelated: adds FormatUsernameHandle helper and test in users package")
def _unrelated(root: Path) -> None:
    _write(
        root,
        "users/handle.go",
        """package users

// FormatUsernameHandle formats a display handle for profile cards.
func FormatUsernameHandle(username string) string {
	if username == "" {
		return ""
	}
	return "@" + username
}
""",
    )
    _write(
        root,
        "users/handle_test.go",
        """package users

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestFormatUsernameHandle(t *testing.T) {
	assert.Equal(t, "@alice", FormatUsernameHandle("alice"))
	assert.Equal(t, "", FormatUsernameHandle(""))
}
""",
    )


@branch("work/anon-def", "Control anon struct trap: adds optional Summary field inside ArticleUpdateValidator.Article")
def _anon_def(root: Path) -> None:
    _edit(
        root,
        "articles/validators.go",
        '\t\tTagList     common.Nullable[[]string] `json:"tagList" binding:"omitnil,notnull"`\n\t} `json:"article"`',
        '\t\tTagList     common.Nullable[[]string] `json:"tagList" binding:"omitnil,notnull"`\n'
        '\t\tSummary     common.Nullable[string]   `json:"summary" binding:"omitnil"`\n'
        '\t} `json:"article"`',
    )


@branch(
    "work/anon-use",
    "Control anon struct consumer: uses ArticleUpdateValidator.Article.Title without touching Summary",
)
def _anon_use(root: Path) -> None:
    _write(
        root,
        "articles/update_title_test.go",
        """package articles

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
)

func TestArticleUpdateTitleOnlyUsesValidator(t *testing.T) {
	asserts := assert.New(t)
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	body := `{"article":{"title":"Updated Title"}}`
	c.Request, _ = http.NewRequest("PUT", "/api/articles/sample", bytes.NewBufferString(body))
	c.Request.Header.Set("Content-Type", "application/json")

	validator := NewArticleUpdateValidator()
	asserts.NoError(validator.Bind(c))
	asserts.True(validator.Article.Title.Set)
	asserts.Equal("Updated Title", validator.Article.Title.Value)
}
""",
    )


# Learned cases: each repeats a clash, a miss or a false alarm recorded in a factory run
# (`learned_from` in oracle.json).
# They come after every older branch, so the older branches keep their timestamps and commit SHAs.


@branch("work/http-page-size-use", "HTTP behaviour consumer: expects GET /api/articles to return 15 of 15 articles")
def _http_page_size_use(root: Path) -> None:
    _write(
        root,
        "articles/list_page_test.go",
        """package articles

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestArticleListShowsFifteenArticles(t *testing.T) {
	asserts := assert.New(t)
	resetDBWithMock()
	for i := 0; i < 15; i++ {
		createArticleWithUser(fmt.Sprintf("Listed %d", i), fmt.Sprintf("listed-%d", i))
	}
	r := setupRouter()
	req, _ := http.NewRequest("GET", "/api/articles", nil)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	asserts.Equal(http.StatusOK, w.Code)
	var resp struct {
		Articles []ArticleListResponse `json:"articles"`
	}
	asserts.NoError(json.Unmarshal(w.Body.Bytes(), &resp))
	asserts.Len(resp.Articles, 15)
}
""",
    )


_REQUEST_HELPER_TEST = """package articles

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
)

func %(name)s(t *testing.T) {
	asserts := assert.New(t)
	r := setupRouter()
	do := func(method, url string) *httptest.ResponseRecorder {
		req, _ := http.NewRequest(method, url, nil)
		w := httptest.NewRecorder()
		r.ServeHTTP(w, req)
		return w
	}
	asserts.Equal(http.StatusOK, do("GET", "%(url)s").Code)
}
"""


@branch("work/helper-url-use", "Route consumer: calls GET /api/tags through a request helper")
def _helper_url_use(root: Path) -> None:
    _write(
        root,
        "articles/tags_helper_test.go",
        _REQUEST_HELPER_TEST % {"name": "TestTagsAnswerThroughHelper", "url": "/api/tags"},
    )


@branch("work/helper-url-other", "Control other route: calls GET /api/articles through a request helper")
def _helper_url_other(root: Path) -> None:
    _write(
        root,
        "articles/articles_helper_test.go",
        _REQUEST_HELPER_TEST % {"name": "TestArticlesAnswerThroughHelper", "url": "/api/articles"},
    )


@branch("work/register-use", "Control route registration: a test calls ArticlesRegister to build its own router")
def _register_use(root: Path) -> None:
    _write(
        root,
        "articles/register_test.go",
        """package articles

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/gothinkster/golang-gin-realworld-example-app/users"
	"github.com/stretchr/testify/assert"
)

func TestFeedNeedsALogin(t *testing.T) {
	r := gin.New()
	group := r.Group("/api/articles")
	group.Use(users.AuthMiddleware(true))
	ArticlesRegister(group)
	req, _ := http.NewRequest("GET", "/api/articles/feed", nil)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)
	assert.Equal(t, http.StatusUnauthorized, w.Code)
}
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
