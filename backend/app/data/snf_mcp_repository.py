"""Care App data through our snf_mcp server: the ONLY way this app reads residents and staff.

The UI sends the signed-in user's Cognito access token and facility with every request (Authorization: Bearer …,
x-facility-id); api/routes.py hands them to this module for the request (use_credentials) and every snf_mcp call
carries them. Nothing comes from settings, and caches are kept per user and facility.

Who the token's user is comes from snf_mcp's `get_caller` (role from Cognito groups, own staff record and permissions);
app/auth/identity.py turns it into the principal whose question gate and plan guard apply here. Then, by role:

  ADMIN / SUPER_ADMIN  every query is the aggregation app/data/resident_view.py builds from the validated plan, run by
                       snf_mcp's `run_query` (PyMongo, read-only, scoped by snf_mcp to SNF_MCP_FACILITY_ID).
  STAFF                only the tools in app/data/staff_tools.yaml, which call the Care App REST API as the user
                       (e.g. list_my_residents: their assigned residents). Before every question the tool must exist in
                       snf_mcp and the plan may use only that tool's fields; the plan then runs in memory over the
                       tool's rows. Anything else: "That isn't supported yet" (DataUnavailable).
"""

import datetime as dt
import hashlib
import logging
from contextvars import ContextVar
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from app.auth.guard import plan_fields
from app.core.stores import TTLCache
from app.data.memory_repository import MemoryResidentRepository
from app.data.repository import (
    FIELD_MAP,
    CallerRefused,
    DataUnavailable,
    NotSupported,
    SessionExpired,
    SourceUnreachable,
    Vocabulary,
    collection_row,
)
from app.data.resident_view import ViewRepository
from app.domain.caller import facility_today
from app.domain.staff import staff_config
from app.schema.plan import Filters

log = logging.getLogger(__name__)
STAFF_TOOLS_FILE = Path(__file__).with_name("staff_tools.yaml")
ADMIN_GROUPS = {"ADMIN", "SUPER_ADMIN"}
_CREDENTIALS: ContextVar[tuple[str, str] | None] = ContextVar("snf_mcp_credentials", default=None)


def use_credentials(token: str, facility_id: str) -> None:
    """The current request's access token and facility (api/routes.py); every snf_mcp call of the request uses them."""
    _CREDENTIALS.set((token, facility_id))


class NoCredentials(DataUnavailable):
    """No access token and facility for this call (outside a request, e.g. at startup)."""
MAX_PAGES = 50


class _AdminQueries(ViewRepository):
    """The resident view's aggregations, run by snf_mcp's run_query (admins only)."""

    name = "snf-mcp-admin"

    def __init__(self, call):
        super().__init__()
        self._call = call

    async def _aggregate(self, pipeline: list[dict], collection: str | None = None) -> list[dict]:
        args = {"collection": collection or self.resident_collection, "pipeline": pipeline}
        return (await self._call("run_query", args)).get("documents") or []


def _populated(rows: list[dict], field: str, which) -> bool:
    """Every resident that must have `field` has it: all of them, or those matching {plan field: value}."""
    need = rows if which in (None, "all") else [r for r in rows if all(r.get(FIELD_MAP[k]) == v for k, v in which.items())]
    return bool(need) and all(r.get(FIELD_MAP[field]) not in (None, "") for r in need)


def _age(r: dict) -> int | None:
    age, born = r.get("age"), r.get("birth_date")
    if not isinstance(age, int) and isinstance(born, str) and len(born) >= 10 and born[4] == "-":
        today = facility_today()  # the facility's date, not the server's
        age = today.year - int(born[:4]) - (today.strftime("%m-%d") < born[5:10])
    return age if isinstance(age, int) and 0 <= age <= 120 else None


def _staff_calls(cfg: dict, days, spec) -> tuple[list[dict], str | None]:
    """The staff tool calls for the asked days (staff_tools.yaml), and what they cover when that is less than asked:
    range_args (one call for the whole range, an open end capped at max_days), else day_arg (one call per day, at
    most max_days); no days, or no end, → the tool's default (`without_days`: what it then returns)."""
    max_days = int(cfg.get("max_days") or 1)
    if not cfg.get("range_args") and not cfg.get("day_arg"):  # the tool returns everything: days filtered here
        return [{}], cfg.get("covers")
    if days is None or (days[1] is None and not cfg.get("range_args")):
        return [{}], cfg.get("without_days")
    first, last = days
    scope = None
    if cfg.get("range_args"):
        if first is None or last is None:  # "since March" / "until Friday": the tool's longest range
            first = first or last - dt.timedelta(days=max_days - 1)
            last = last or first + dt.timedelta(days=max_days - 1)
            scope = f"from {first:%b %-d, %Y} to {last:%b %-d, %Y}"
        if (last - first).days >= max_days or first > last:
            raise NotSupported(f"{cfg['tool']} covers at most {max_days} days", (f"{spec.label} over {max_days} days",))
        return [{cfg["range_args"]["start"]: first.isoformat(), cfg["range_args"]["end"]: last.isoformat()}], scope
    first = first or last
    if (last - first).days >= max_days or first > last:
        raise NotSupported(f"{cfg['tool']} covers at most {max_days} days", (f"{spec.label} history",))
    return [{cfg["day_arg"]: (first + dt.timedelta(days=i)).isoformat()} for i in range((last - first).days + 1)], scope


def _pipeline(spec, days, tz: ZoneInfo) -> list[dict]:
    """The run_query aggregation for a registry collection: the asked days (local) on its date field, one row per
    element of `unwind`, each relation's record joined in, and only the paths the registry reads."""
    stages: list[dict] = []
    date_field = spec.fields.get(spec.source.get("date_field") or "")
    if days and date_field and date_field.paths:
        first, last = days
        bound = []
        for op, day in (("$gte", first), ("$lt", last + dt.timedelta(days=1) if last else None)):
            if day is not None:
                utc = dt.datetime.combine(day, dt.time(), tz).astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                bound.append({op: [f"${date_field.paths[0]}", {"$dateFromString": {"dateString": utc}}]})
        stages.append({"$match": {"$expr": {"$and": bound}}})
    if spec.source.get("unwind"):
        stages.append({"$unwind": f"${spec.source['unwind']}"})
    for name, rel in spec.relations.items():
        stages.append({"$lookup": {"from": rel["collection"], "localField": rel["local"], "foreignField": rel["foreign"],
                                   "as": name, "pipeline": [{"$project": {"_id": 0, **rel.get("fields", {})}}]}})  # fmt: skip
    roots = {p.split(".")[0] for f in spec.fields.values() for p in (*f.paths, f.fallback) if p}
    roots.discard("")
    if spec.source.get("as_of"):
        roots.add(spec.source["as_of"].split(".")[0])
    stages.append({"$project": {"_id": 0, **dict.fromkeys(sorted(roots), 1)}})
    return stages


def _key(*parts) -> str:
    return "R-" + hashlib.sha1("|".join(str(p or "") for p in parts).encode()).hexdigest()[:10].upper()


def _caseload(rows: list[dict], facility_id: str, caller: dict) -> MemoryResidentRepository:
    """list_my_residents rows → resident view records + family and staff documents (relations.py, staff.py rules).
    Every row is assigned to the caller (that is the endpoint), so their key goes into each resident's staff list."""
    me, profile = caller.get("c_name") or "", caller.get("profile") or {}
    staff = {me: {"cName": me, "name": profile.get("name"), "designation": profile.get("designation"), "active": True}}
    records, family = [], []
    for r in rows:
        name = (r.get("name") or "").strip()
        first, _, last = name.partition(" ")
        rid = _key(name, r.get("unit"))
        team = [p for p in r.get("assigned_staff") or [] if p.get("name") and p.get("name") != profile.get("name")]
        for p in team:
            staff.setdefault(p["name"], {"cName": p["name"], "name": p["name"], "designation": p.get("role"), "active": True})
        doctor = r.get("primary_physician")
        if doctor:
            staff.setdefault(doctor, {"cName": doctor, "name": doctor, "designation": None, "active": True})
        records.append({
            "id": rid, "residentId": rid, "firstName": first, "lastName": last, "facilityId": facility_id,
            "wing": facility_id, "status": str(r.get("status") or "unknown").lower(), "careType": r.get("care_type") or None,
            "gender": None,
            "age": _age(r), "roomNumber": r.get("unit") or "", "admissionDate": r.get("admission_date"),
            "createdDate": r.get("created_date"), "dischargeDate": r.get("discharge_date"), "primaryCaregiver": [p["name"] for p in team],
            "assignedStaff": [me, *(p["name"] for p in team)], "primaryPhysicianCName": doctor,
            "emergencyContact": {"name": "", "relationship": "", "phone": ""},
        })  # fmt: skip
        family += [{"_id": f"{rid}-{i}", "residentId": rid, "name": m.get("name"), "relation": m.get("role"),
                    "type": "Family"} for i, m in enumerate(r.get("family_members") or [])]  # fmt: skip
    return MemoryResidentRepository(records, family, list(staff.values()))


class SnfMcpRepository:
    """The repository interface (app/data/repository.py), routed by the token user's role (see module docstring)."""

    name = "snf-mcp"

    per_caller = True  # data depends on the request's user and facility (api/routes.py, engine/service.py)

    def __init__(
        self, url: str, timeout_seconds: float, log_responses: bool = False, tools_file: Path = STAFF_TOOLS_FILE,
        cache_seconds: float = 60.0,
    ):  # fmt: skip
        self._url, self._timeout, self._log_responses = url, timeout_seconds, log_responses
        self._tools_cfg = yaml.safe_load(tools_file.read_text(encoding="utf-8"))
        self._admin = _AdminQueries(lambda tool, args: self._call(tool, args))
        self._cache = TTLCache(1024, cache_seconds)  # per user + facility (the token is never a key itself)

    @staticmethod
    def _credentials() -> tuple[str, str]:
        creds = _CREDENTIALS.get()
        if not creds:
            raise NoCredentials("no access token and facility for this snf_mcp call")
        return creds

    @property
    def _facility(self) -> str:
        return self._credentials()[1]

    async def init(self) -> None:
        return None  # nothing to load without a user: every request brings its own token and facility

    async def close(self) -> None:
        return None

    # ------------------------------------------------------------------ who is asking, and which path
    async def _cached(self, key: str, load):
        token, facility = self._credentials()
        user = hashlib.sha256(f"{token}|{facility}".encode()).hexdigest()[:24]
        hit = self._cache.get(f"{user}|{key}")
        if hit is None:
            hit = await load()
            self._cache.set(f"{user}|{key}", hit)
        return hit

    async def caller(self) -> dict:
        """The token's user (c_name, groups, facility_id, profile), from get_caller. A refusal of the identity check
        ("Facility not permitted for this user.") is CallerRefused, never "not supported"."""

        async def load():
            try:
                return await self._call("get_caller", {})
            except (SessionExpired, SourceUnreachable):
                raise
            except DataUnavailable as exc:
                raise CallerRefused(str(exc)) from exc

        return await self._cached("caller", load)

    async def _is_admin(self) -> bool:
        return bool(ADMIN_GROUPS & set((await self.caller()).get("groups") or []))

    async def for_plan(self, plan):
        """The repository that runs this plan: run_query for admins; for staff, the configured API tool, after
        checking that it exists and provides every field the plan uses."""
        if await self._is_admin():
            return self._admin
        subject = plan.entity or "resident"
        cfg = self._tools_cfg.get(subject) or {}
        if cfg.get("tool") not in await self._tool_names():
            raise NotSupported(f"no snf_mcp tool for staff questions about {subject}")
        allowed, data = set(cfg.get("fields") or []), None
        if subject != "staff":
            data = await self._staff_residents()
            rows = await data.find(Filters())
            allowed |= {f for f, which in (cfg.get("fields_when_populated") or {}).items() if _populated(rows, f, which)}
        missing = plan_fields(plan) - allowed
        for field, values in (cfg.get("only_values") or {}).items():  # values the tool never returns
            f = getattr(plan.filters, field, None)
            if f is not None and {*(f.include or []), *(f.exclude or [])} - set(values):
                missing.add(field)
        if missing:
            raise NotSupported(f"not available to staff through {cfg['tool']}: {', '.join(sorted(missing))}",
                               tuple(sorted(missing)))
        return data if data is not None else await self._staff_directory(plan, cfg)

    async def collection_values(self, spec) -> dict[str, list[str]]:
        """The values recorded in a registry collection's `vocabulary` text fields (e.g. ride destinations), cached
        per user and facility; {} when they cannot be read (the question then goes to the model). Admins: one
        run_query $group; staff: the values in the rows their API tool returns."""
        names = [n for n, f in spec.fields.items() if f.vocabulary and len(f.paths) == 1 and "." not in f.paths[0]]
        if not names:
            return {}

        async def load() -> dict[str, list[str]]:
            try:
                if await self._is_admin():
                    group = {n: {"$addToSet": f"${spec.fields[n].paths[0]}"} for n in names}
                    docs = (await self._call("run_query", {"collection": spec.source["collection"], "pipeline": [
                        {"$group": {"_id": None, **group}}, {"$project": {"_id": 0}}]})).get("documents") or [{}]  # fmt: skip
                    found = docs[0] if docs else {}
                else:
                    rows, _ = await self.collection_rows(spec, None, "UTC", fields=set(names))
                    found = {n: [r.get(n) for r in rows] for n in names}
            except (SessionExpired, SourceUnreachable, CallerRefused):
                raise
            except DataUnavailable as exc:
                log.info("collection values not loaded: %s", exc)
                return {}
            return {n: sorted({str(v).strip() for v in found.get(n) or [] if isinstance(v, str) and v.strip()}) for n in names}

        return await self._cached(f"values:{spec.name}", load)

    def staff_tool_for(self, collection: str) -> str | None:
        """The staff API tool of a registry collection (staff_tools.yaml), for the response's mcpCall."""
        return (self._tools_cfg.get(collection) or {}).get("tool")

    async def collection_rows(self, spec, days, timezone: str, fields: set[str] | None = None) -> tuple[list[dict], str | None]:
        """The rows of a registry collection read straight from the Care App (resident_schema.yaml `collections` with a
        `source`), and the scope they cover (None = all records). Admins: one run_query aggregation built from the
        registry (unwind, related records joined in, the asked days pushed down); snf_mcp scopes it to the facility.
        Staff: the collection's API tool in staff_tools.yaml, or "not supported"."""
        tz = ZoneInfo(timezone)
        if await self._is_admin():
            docs = (await self._call("run_query", {"collection": spec.source["collection"],
                                                   "pipeline": _pipeline(spec, days, tz)})).get("documents") or []  # fmt: skip
            return [collection_row(spec, d, tz) for d in docs], None
        cfg = self._tools_cfg.get(spec.name)
        if not cfg or cfg.get("tool") not in await self._tool_names():
            raise NotSupported(f"no snf_mcp tool for staff questions about {spec.name}", (spec.label,))
        missing = sorted((fields or set()) - set(cfg["fields"]))  # e.g. a ride's price: not in the app's ride list
        if missing:
            labels = tuple(spec.fields[n].label or n for n in missing if n in spec.fields)
            raise NotSupported(f"{cfg['tool']} does not return {', '.join(missing)}", labels)
        calls, scope = _staff_calls(cfg, days, spec)
        rows: list[dict] = []
        for extra in calls:
            rows += await self._pages(cfg["tool"], {**(cfg.get("args") or {}), **extra}, cfg["rows"])
        return [collection_row(spec, r, tz, keys=cfg["fields"]) for r in rows], scope

    @property
    def staff_suggestions(self) -> list[dict]:
        """Follow-up questions offered to staff (staff_tools.yaml `suggestions`): ones their tools can answer."""
        return list(self._tools_cfg.get("suggestions") or [])

    async def _active(self):
        return self._admin if await self._is_admin() else await self._staff_residents()

    # ------------------------------------------------------------------ staff: API tools only
    async def _tool_names(self) -> set[str]:
        return await self._cached("tools", self._list_tools)

    async def _staff_residents(self) -> MemoryResidentRepository:
        cfg = self._tools_cfg["resident"]

        async def load():
            if cfg["tool"] not in await self._tool_names():
                raise NotSupported(f"snf_mcp has no '{cfg['tool']}' tool")
            rows = await self._pages(cfg["tool"], cfg.get("args") or {}, "residents")
            return _caseload(rows, self._facility, await self.caller())

        return await self._cached("staff-residents", load)

    async def _staff_directory(self, plan, cfg: dict) -> MemoryResidentRepository:
        """find_staff per designation the plan names (the API lists only supervisors without one)."""
        f = plan.filters
        designations = set(f.staff_designation.include if f.staff_designation else [])
        roles = staff_config().roles
        for role in f.staff_role.include if f.staff_role else []:
            designations.update(roles.get(role, []))
        if not designations:
            raise NotSupported("staff directory questions from staff need a role or designation")
        people: dict[str, dict] = {}
        for d in sorted(designations):
            for s in await self._pages(cfg["tool"], {"designation": d, **(cfg.get("args") or {})}, "staff"):
                people.setdefault(s["name"], {"cName": s["name"], "name": s["name"], "designation": s.get("designation"),
                                              "active": True})  # fmt: skip
        return MemoryResidentRepository([], [], list(people.values()))

    async def _pages(self, tool: str, args: dict, key: str) -> list[dict]:
        rows: list[dict] = []
        for page in range(1, MAX_PAGES + 1):
            data = await self._call(tool, {**args, "page": page})
            rows += data.get(key) or []
            if not data.get("has_more"):
                break
        return rows

    # ------------------------------------------------------------------ the repository interface
    async def vocabulary(self) -> Vocabulary:
        """Names and values the caller may see. Admins also get every status and care type of the facility
        (get_field_values); staff the configured statuses, so a value none of their residents has is still understood."""
        if _CREDENTIALS.get() is None:
            return Vocabulary()  # outside a request (startup): each caller's names are loaded with their first question
        try:
            if await self._is_admin():
                vocab = await self._admin.vocabulary()
                values = (await self._call("get_field_values", {})).get("values") or {}
            else:
                vocab = await (await self._staff_residents()).vocabulary()
                values = self._tools_cfg.get("values") or {}
        except DataUnavailable as exc:  # no names to learn; the questions themselves get "not supported"
            log.warning("vocabulary not loaded: %s", exc)
            return Vocabulary()
        vocab.statuses = sorted({*vocab.statuses, *(v.lower() for v in values.get("status") or [])})
        vocab.care_types = sorted({*vocab.care_types, *(values.get("careType") or [])})
        return vocab

    def __getattr__(self, name: str):
        """Every other query method (count, find, group_count, staff_*, ...) runs on the caller's path."""
        if name.startswith("_") or not callable(getattr(MemoryResidentRepository, name, None)):
            raise AttributeError(name)

        async def call(*args, **kwargs):
            return await getattr(await self._active(), name)(*args, **kwargs)

        return call

    # ------------------------------------------------------------------ MCP over HTTP
    async def _call(self, tool: str, args: dict) -> dict:
        result = await self._session(lambda client: client.call_tool(tool, args))
        if result.is_error:  # an unknown tool also comes back as an error result
            raise DataUnavailable(" ".join(getattr(c, "text", "") for c in result.content)[:300] or f"'{tool}' failed")
        data = result.structured_content or {}
        if self._log_responses:  # development only (SNF_MCP_LOG_RESPONSES): resident data
            log.info("snf_mcp response", extra={"tool": tool, "tool_args": args, "response": data})
        return data

    def _headers(self) -> dict[str, str]:
        token, facility = self._credentials()
        return {"Authorization": f"Bearer {token}", "x-facility-id": facility}

    async def _list_tools(self) -> set[str]:
        return {t.name for t in (await self._session(lambda client: client.list_tools())).tools}

    async def _session(self, action):
        result = None  # raised only after the client closed: inside it, errors come back wrapped in an ExceptionGroup
        statuses: list[int] = []  # the MCP client reports an HTTP error only as "Server returned an error response"

        async def seen(response) -> None:
            statuses.append(response.status_code)

        try:
            async with create_mcp_http_client(headers=self._headers()) as http:
                http.event_hooks["response"].append(seen)  # before the session opens: its first request may be refused
                async with Client(streamable_http_client(self._url, http_client=http),
                                  read_timeout_seconds=self._timeout) as client:  # fmt: skip
                    result = await action(client)
        except Exception as exc:  # token rejected or expired (401), refused (403), server down, wrong URL, protocol error
            root = exc
            while isinstance(root, BaseExceptionGroup) and root.exceptions:
                root = root.exceptions[0]
            detail = f"snf_mcp call to {self._url} failed: {type(root).__name__}: {root} (HTTP {statuses or '-'})"
            if 401 in statuses:
                raise SessionExpired(detail) from exc
            if 403 in statuses:
                raise CallerRefused("Your account doesn't have access to this facility.") from exc
            raise SourceUnreachable(detail) from exc
        if result is None:
            raise DataUnavailable("snf_mcp returned nothing")
        return result
