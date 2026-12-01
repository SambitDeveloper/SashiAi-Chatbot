"""Registry collections read straight from the Care App (resident_schema.yaml `collections` with a `source`): beds and
transport requests are config only; one generic path reads, filters, groups and answers them, and one fast path
(app/nlu/direct_query.collection_plan) understands their questions without the model. The expected numbers are the
ones the former bed and transport modules gave on the same data (proved equal before they were removed)."""

import datetime as dt
import json

import pytest

from app.auth.principal import Principal
from app.data.memory_repository import MemoryResidentRepository
from app.data.repository import NotSupported
from app.data.snf_mcp_repository import SnfMcpRepository, use_credentials
from app.engine.executor import execute
from app.engine.responder import build_response
from app.engine.service import QueryService
from app.schema import INTENT_ROUTES_FILE
from app.schema.plan import QueryPlan
from app.schema.registry import collection_of, collections_named
from tests.conftest import FakeTranslator

# 3 rooms, 6 beds: the Care App `beds` collection (one document per room, PointClickCare sync)
ROOMS = [
    {"roomId": 101, "updatedAt": {"$date": "2026-11-27T05:44:15.412Z"}, "beds": [
        {"id": 1, "description": "A", "isOccupied": True, "isMedicareCertified": True, "isMedicaidCertified": True},
        {"id": 2, "description": "B", "isOccupied": False, "isMedicareCertified": True, "isMedicaidCertified": False}]},
    {"roomId": 102, "updatedAt": {"$date": "2026-11-27T05:44:15.412Z"}, "beds": [
        {"id": 3, "description": "A", "isOccupied": True, "isMedicareCertified": False, "isMedicaidCertified": True},
        {"id": 4, "description": "B", "isOccupied": True, "isCompanionBed": True}]},
    {"roomId": 103, "updatedAt": {"$date": "2026-11-27T05:44:15.412Z"}, "beds": [
        {"id": 5, "description": "A", "isOccupied": False, "isMedicaidCertified": True},
        {"id": 6, "description": "B", "isOccupied": True}]},
]  # fmt: skip
# 4 rides, as the staff API tool returns them (facility local time)
RIDES = [
    {"resident": "Eleanor Vance", "unit": "101", "status": "Pending", "destination_type": "Hospital",
     "address": "1 Main St", "appointment_time": "2026-11-27 10:00", "pickup_time": "2026-11-27 09:30",
     "round_trip": True, "driver": None},
    {"resident": "Eleanor Vance", "unit": "101", "status": "Completed", "destination_type": "Dentist",
     "address": "2 Oak Ave", "appointment_time": "2026-11-25 14:00", "pickup_time": "2026-11-25 13:30",
     "round_trip": False, "driver": "Sam Driver"},
    {"resident": "Tom Ray", "unit": "102", "status": "Approved", "destination_type": "Hospital",
     "address": "1 Main St", "appointment_time": "2026-11-28 11:00", "pickup_time": "2026-11-28 10:30",
     "round_trip": True, "driver": "Sam Driver"},
    {"resident": "Tom Ray", "unit": "102", "status": "Cancelled", "destination_type": "Shopping",
     "address": "Mall", "appointment_time": "2026-10-10 11:00", "pickup_time": "2026-10-10 10:30",
     "round_trip": False, "driver": None},
]  # fmt: skip

# the same rides as tests/test_transport.RIDES, as the Care App stores them (UTC instants; resident and driver joined)
DOCS = [
    {"status": r["status"], "destinationType": r["destination_type"], "address": r["address"], "roundTrip": r["round_trip"],
     "appointmentStartTime": {"$date": r["appointment_time"].replace(" ", "T") + ":00Z"},
     "pickupTime": {"$date": r["pickup_time"].replace(" ", "T") + ":00Z"},
     "resident": [{"firstName": r["resident"].split()[0], "lastName": r["resident"].split()[1], "unitNo": r["unit"]}],
     "driver": [{"name": r["driver"]}] if r["driver"] else []}
    for r in RIDES
]  # fmt: skip


# care conferences as the Care App stores them, residents / family / care team / host joined in (several each)
CONFERENCES = [
    {"status": "COMPLETED", "date": {"$date": "2026-11-02T00:00:00Z"}, "startTime": "10:00", "duration": 40,
     "meetingType": "Quarterly Review", "where": "In Person", "location": "Room A",
     "residents": [{"firstName": "Eleanor", "lastName": "Vance"}], "family": [{"name": "Margaret Vance"}],
     "team": [{"name": "Nurse Sarah Jenkins, RN"}, {"name": "Sam Driver"}], "host": [{"name": "Dr Priya Raman"}]},
    {"status": "SCHEDULED", "date": {"$date": "2026-12-03T00:00:00Z"}, "startTime": "14:30", "duration": 30,
     "meetingType": "Care Plan", "where": "Zoom",
     "residents": [{"firstName": "Eleanor", "lastName": "Vance"}, {"firstName": "Harold", "lastName": "Finch"}],
     "family": [], "team": [{"name": "Nurse Sarah Jenkins, RN"}], "host": [{"name": "Dr Priya Raman"}]},
    {"status": "CANCELLED", "date": {"$date": "2026-11-20T00:00:00Z"}, "startTime": "09:00", "duration": 60,
     "meetingType": "Care Plan", "where": "Phone", "residents": [{"firstName": "Harold", "lastName": "Finch"}],
     "family": [], "team": [], "host": [{"name": "Sam Driver"}]},
]  # fmt: skip


# chat, as the Care App stores it (with the people joined in) after snf_mcp removed the encrypted text and keys
EV, HF, SJ = ({"firstName": "Eleanor", "lastName": "Vance"}, {"firstName": "Harold", "lastName": "Finch"},
              {"name": "Nurse Sarah Jenkins, RN"})  # fmt: skip
CHATS = [
    {"type": "DIRECT", "participants": [{"cName": "r1"}, {"cName": "s1"}], "residents": [EV], "staff": [SJ],
     "lastMessage": {"sentAt": {"$date": "2026-11-08T10:00:00Z"}, "status": "DELIVERED"}},
    {"type": "DIRECT", "participants": [{"cName": "r2"}, {"cName": "s1"}], "residents": [HF], "staff": [SJ],
     "lastMessage": {"sentAt": {"$date": "2026-10-20T10:00:00Z"}, "status": "READ"}},
    {"type": "GROUP", "group": {"name": "Night shift"}, "participants": [{"cName": "s1"}, {"cName": "s2"}, {"cName": "s3"}],
     "residents": [], "staff": [SJ, {"name": "Sam Driver"}], "lastMessage": {"sentAt": {"$date": "2026-11-09T07:00:00Z"},
                                                                           "status": "SENT"}},
]  # fmt: skip
MESSAGES = [
    {"senderRole": "RESIDENT", "messageType": "USER", "status": "READ", "createdAt": {"$date": "2026-11-08T09:00:00Z"},
     "attachments": [], "sender_resident": [EV], "sender_staff": [], "conversation": [{"type": "DIRECT"}]},
    {"senderRole": "STAFF", "messageType": "USER", "status": "DELIVERED", "createdAt": {"$date": "2026-11-08T10:00:00Z"},
     "attachments": [{"type": "IMAGE"}], "sender_resident": [], "sender_staff": [SJ], "conversation": [{"type": "DIRECT"}]},
    {"senderRole": "STAFF", "messageType": "USER", "status": "SENT", "createdAt": {"$date": "2026-11-09T07:00:00Z"},
     "attachments": [], "sender_resident": [], "sender_staff": [{"name": "Sam Driver"}],
     "conversation": [{"type": "GROUP", "group": {"name": "Night shift"}}]},
    {"senderRole": "RESIDENT", "messageType": "USER", "status": "READ", "createdAt": {"$date": "2026-10-20T10:00:00Z"},
     "attachments": [{"type": "FILE"}, {"type": "IMAGE"}], "sender_resident": [HF], "sender_staff": [],
     "conversation": [{"type": "DIRECT"}]},
]  # fmt: skip


class Repo(MemoryResidentRepository):
    collection_documents = {"beds": [{**room, "beds": b} for room in ROOMS for b in room["beds"]],  # as $unwind gives
                            "transportationrequests": DOCS, "careConferences": CONFERENCES,
                            "conversations": CHATS, "messages": MESSAGES}  # fmt: skip


async def run(**plan) -> dict:
    p = QueryPlan.model_validate(plan)
    return build_response(p, await execute(p, Repo()))


@pytest.mark.parametrize(
    ("question", "plan", "count"),
    [
        ("How many beds are there?", {"action": "count"}, 6),
        ("How many beds are available?", {"action": "count", "filters": {"bed_status": {"include": ["available"]}}}, 2),
        ("How many Medicare beds are occupied?", {"action": "count", "filters": {
            "bed_status": {"include": ["occupied"]}, "bed_medicare": {"include": ["medicare"]}}}, 1),
        ("How many beds in room 102?", {"action": "count", "filters": {"bed_room": {"include": ["102"]}}}, 2),
    ],
)
async def test_bed_counts(question, plan, count):
    assert (await run(entity="bed", **plan))["count"] == count


async def test_bed_breakdowns_give_the_occupancy_and_the_rooms():
    rate = await run(entity="bed", action="breakdown", group_by=["bed_status"])
    assert {b["key"]: (b["count"], b["percentage"]) for b in rate["breakdown"]} == {"occupied": (4, 66.7),
                                                                                    "available": (2, 33.3)}
    assert rate["summaryText"].startswith("6 beds (as of Nov 27, 2026 05:44): Occupied: 4 (66.7%)")
    rooms = await run(entity="bed", action="breakdown", group_by=["bed_room"],
                      filters={"bed_status": {"include": ["available"]}})  # fmt: skip
    assert [(b["key"], b["count"]) for b in rooms["breakdown"]] == [("101", 1), ("103", 1)]


@pytest.mark.parametrize(
    ("masked", "plan", "count"),
    [
        ("How many rides are pending?", {"filters": {"ride_status": {"include": ["Pending"]}}}, 1),
        ("How many round trip rides?", {"filters": {"ride_round_trip": {"include": ["round_trip"]}}}, 2),
        ("How many rides for resident_1?", {"filters": {"ride_resident": {"include": ["Eleanor Vance"]}}}, 2),
        ("How many rides this week?", {"filters": {"ride_date": {"start": "2026-11-23", "end": "2026-11-29"}}}, 3),
        ("How many rides last month?", {"filters": {"ride_date": {"start": "2026-10-01", "end": "2026-10-31"}}}, 1),
        ("Unassigned rides", {"filters": {"ride_status": {"include": ["Pending", "Approved"]},
                                          "ride_driver": {"missing": True}}}, 1),
    ],
)
async def test_ride_counts(masked, plan, count):
    assert (await run(entity="ride", action="count", **plan))["count"] == count


async def test_ride_breakdowns_and_lists_from_the_registry_only():
    drivers = await run(entity="ride", action="breakdown", group_by=["ride_driver"])
    assert [(b["label"], b["count"]) for b in drivers["breakdown"]] == [("Not recorded", 2), ("Sam Driver", 2)]
    listed = await run(entity="ride", action="list", filters={"ride_resident": {"include": ["Eleanor Vance"]}},
                       sort={"field": "ride_date", "direction": "asc"})  # fmt: skip
    assert listed["headline"] == "2 transport requests"
    first = listed["residentsSample"][0]
    assert first["firstName"] == "Eleanor Vance" and first["ride_status"] == "Completed" and first["ride_date"] == "2026-11-25"
    assert first["ride_round_trip"] == "One way" and first["ride_room"] == "101"


def test_the_model_gets_a_collection_section_only_when_the_question_names_it():
    assert collections_named("How many rides are pending?") == ("transportationrequests",)
    assert collections_named("What is the bed occupancy?") == ("beds",)
    assert collections_named("How many residents are active?") == ()
    assert collections_named("and tomorrow?", '{"action": "count", "entity": "ride"}') == ("transportationrequests",)


ADMIN = Principal(kind="admin", id="a-1", facility_id="FAC-A")


async def test_a_model_plan_about_rides_runs_on_the_generic_path(settings):
    question = "How many requests are waiting for approval?"  # no ride word: today's transport module never sees it
    plan = {"action": "count", "entity": "ride", "filters": {"ride_status": {"include": ["Pending"]}}}
    service = QueryService(Repo(), FakeTranslator({question: plan}), settings)
    await service.refresh_vocabulary()
    r = await service.handle(question, principal=ADMIN)
    assert r["response"]["count"] == 1 and r["response"]["headline"] == "1 transport request"
    assert r["intent"]["category"] == "TRANSPORT_QUERY" and r["policy"]["policyCategory"] == "TRANSPORT_INTENT"
    assert r["mcpCall"]["params"]["name"] == "snf_mcp.run_query:transportationrequests"


# ======================================================================== SnfMcpRepository.collection_rows
STAFF_CONFERENCE = {"date": "2026-12-03", "start_time": "14:30", "duration_minutes": 30, "status": "SCHEDULED",
                    "meeting_type": "Care Plan", "where": "Zoom", "location": None,
                    "residents": ["Eleanor Vance (101)", "Harold Finch (104)"], "resident_names": ["Eleanor Vance", "Harold Finch"],
                    "host": "Dr Priya Raman", "care_team": ["Nurse Sarah Jenkins, RN"], "family": []}  # fmt: skip


def _repo(groups, tools=("list_transport_requests",)):
    caller = {"c_name": "u", "groups": groups, "facility_id": "fac-1", "profile": None}
    repo = SnfMcpRepository("http://mcp.test/mcp", 5)
    use_credentials("token", "fac-1")
    sent: list = []

    async def call(tool, args):
        sent.append((tool, args))
        return {"get_caller": caller, "run_query": {"caller": caller, "documents": DOCS[:1]},
                "list_transport_requests": {"rides": RIDES[:1], "has_more": False},
                "list_care_conferences": {"conferences": [STAFF_CONFERENCE], "has_more": False}}[tool]  # fmt: skip

    async def list_tools():
        return set(tools)

    repo._call, repo._list_tools = call, list_tools
    return repo, sent


async def test_admins_read_through_one_registry_built_run_query():
    repo, sent = _repo(["ADMIN"])
    rows, scope = await repo.collection_rows(collection_of("ride"), (dt.date(2026, 11, 27), dt.date(2026, 11, 27)),
                                             "America/New_York")  # fmt: skip
    assert scope is None and rows[0]["ride_resident"] == "Eleanor Vance" and rows[0]["ride_date"] == "2026-11-27"
    (tool, args), = [s for s in sent if s[0] == "run_query"]
    text = json.dumps(args["pipeline"])
    assert args["collection"] == "transportationrequests"
    assert '"from": "residents", "localField": "cName", "foreignField": "cName", "as": "resident"' in text
    assert '"from": "staffs", "localField": "driverCName", "foreignField": "cName", "as": "driver"' in text
    assert "2026-11-27T05:00:00Z" in text and "2026-11-28T05:00:00Z" in text  # the facility's day, in UTC
    beds_repo, beds_sent = _repo(["ADMIN"])
    await beds_repo.collection_rows(collection_of("bed"), None, "UTC")
    assert {"$unwind": "$beds"} in [s for t, a in beds_sent if t == "run_query" for s in a["pipeline"]]


async def test_staff_read_through_their_api_tool_or_not_at_all():
    repo, sent = _repo(["STAFF"])
    rows, scope = await repo.collection_rows(collection_of("ride"), None, "UTC")
    assert scope == "from now on" and rows[0]["ride_resident"] == "Eleanor Vance" and rows[0]["ride_round_trip"] == "round_trip"
    await repo.collection_rows(collection_of("ride"), (dt.date(2026, 11, 23), dt.date(2026, 11, 29)), "UTC")
    days = [a.get("date") for t, a in sent if t == "list_transport_requests"]
    assert days == [None, *(f"2026-11-{d}" for d in range(23, 30))]
    assert not [t for t, _ in sent if t == "run_query"]
    with pytest.raises(NotSupported):
        await repo.collection_rows(collection_of("ride"), (dt.date(2026, 10, 1), dt.date(2026, 10, 31)), "UTC")
    with pytest.raises(NotSupported):
        await repo.collection_rows(collection_of("bed"), None, "UTC")  # no staff tool for beds


# ======================================================================== the fast path, through the whole service
STAFF_TRANSPORT = Principal(kind="staff", id="s-1", facility_id="FAC-A", scope_key="s-1",
                            modules=frozenset({"transport", "transport requests"}))  # fmt: skip
STAFF_NONE = Principal(kind="staff", id="s-2", facility_id="FAC-A", scope_key="s-2", modules=frozenset())


@pytest.mark.parametrize(
    ("question", "count", "category"),
    [
        ("How many beds are available?", 2, "BED_QUERY"),
        ("What is the bed occupancy?", 6, "BED_QUERY"),
        ("Is room 101 occupied?", 1, "BED_QUERY"),
        ("How many transport requests are pending?", 1, "TRANSPORT_QUERY"),
        ("How many rides does Eleanor Vance have?", 2, "TRANSPORT_QUERY"),  # a resident's name: resident_1 → the field
        ("How many travel pickup has scheduled this year 2026?", 4, "TRANSPORT_QUERY"),  # staging q_551d5e4f6b1c
        ("Unassigned rides", 1, "TRANSPORT_QUERY"),
    ],
)
async def test_collection_questions_are_answered_without_the_model(settings, question, count, category):
    fake = FakeTranslator({})  # any model call fails the test
    service = QueryService(Repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(question, principal=ADMIN)
    assert r["tier"] == "direct" and r["tokensConsumed"] == 0 and fake.calls == []
    assert r["response"]["count"] == count and r["intent"]["category"] == category


async def test_a_word_the_registry_does_not_explain_goes_to_the_model_with_the_collection_section(settings):
    question = "Which residents are going to the hospital tomorrow?"  # no ride word: never a collection question
    assert collections_named(question) == ()
    question = "Which rides go to the airport?"  # a destination never recorded: the fast path does not know it
    plan = {"action": "list", "entity": "ride", "filters": {"ride_destination": {"include": ["airport"]}}}
    fake = FakeTranslator({question: plan})
    service = QueryService(Repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(question, principal=ADMIN)
    assert r["tier"] == "llm" and r["response"]["count"] == 0 and len(fake.calls) == 1


async def test_staff_need_the_collection_permission(settings):
    service = QueryService(Repo(), FakeTranslator({}), settings)
    await service.refresh_vocabulary()
    denied = await service.handle("How many rides are pending?", principal=STAFF_NONE)
    assert denied["policy"]["policyCategory"] == "ACCESS_DENIED" and "Transport requests" in denied["response"]["summaryText"]
    allowed = await service.handle("How many rides are pending?", principal=STAFF_TRANSPORT)
    assert allowed["response"]["count"] == 1
    assert "assigned residents" not in allowed["response"]["summaryText"]  # rides are the facility's, not a caseload


async def test_the_snf_mcp_repository_runs_collection_plans_itself_for_admins_and_staff():
    """Regression (live check 2026-11-30): execute() handed collection plans to the per-plan view of SnfMcpRepository
    (for_plan), which has no collection reader."""
    for groups in (["ADMIN"], ["STAFF"]):
        repo, _ = _repo(groups)
        data = await execute(QueryPlan.model_validate({"action": "count", "entity": "ride"}), repo)
        assert data.matched == 1


# ======================================================================== numbers, units, dates, people (2026-11-30)
import yaml  # noqa: E402

from app.nlu.direct_query import collection_plan  # noqa: E402
from app.schema.registry import collections  # noqa: E402

LANG = yaml.safe_load(INTENT_ROUTES_FILE.read_text(encoding="utf-8"))["direct"]["collections"]
SAM = {"person_1": {"staff": ["Sam Driver"], "resident": []}}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How many round trip ride happened on July month 2026?",  # the user's questions
         {"action": "count", "filters": {"ride_date": {"start": "2026-07-01", "end": "2026-07-31"},
                                         "ride_round_trip": {"include": ["round_trip"]}}}),
        ("How many ride trips prices were more than 40 ?", {"action": "count", "filters": {"ride_price": {"above": 40.0}}}),
        ("ride trip price which is more than 40", {"action": "list", "filters": {"ride_price": {"above": 40.0}}}),
        ("How many trip covered more than 20 k.m ?", {"action": "count", "filters": {"ride_distance": {"above": 12.4274}}}),
        ("Rides that cost between $20 and $50", {"action": "count", "filters": {"ride_price": {"min": 20.0, "max": 50.0}}}),
        ("Rides longer than 2 hours", {"action": "count", "filters": {"ride_travel_time": {"above": 120.0}}}),
        ("Rides costing more than 40 and covering more than 5 miles",
         {"action": "count", "filters": {"ride_price": {"above": 40.0}, "ride_distance": {"above": 5.0}}}),
        ("How many paid rides?", {"action": "count", "filters": {"ride_complimentary": {"include": ["paid"]}}}),
        ("Show rides with no price recorded", {"action": "list", "filters": {"ride_price": {"missing": True}}}),
        ("What is the average distance of completed round trips?",
         {"action": "aggregate", "aggregate": {"op": "avg", "field": "ride_distance"},
          "filters": {"ride_status": {"include": ["Completed"]}, "ride_round_trip": {"include": ["round_trip"]}}}),
        ("How much did all rides cost last month?",
         {"action": "aggregate", "aggregate": {"op": "sum", "field": "ride_price"},
          "filters": {"ride_date": {"start": "2026-10-01", "end": "2026-10-31"}}}),
        ("Average distance of rides by driver",
         {"action": "aggregate", "aggregate": {"op": "avg", "field": "ride_distance"}, "group_by": ["ride_driver"]}),
        ("Which resident has the most rides?", {"action": "breakdown", "group_by": ["ride_resident"]}),
        ("What percentage of rides are round trips?", {"action": "breakdown", "group_by": ["ride_round_trip"]}),
        ("How many rides did person_1 complete in July 2026?",  # a staff name: the field holding staff names
         {"action": "count", "filters": {"ride_date": {"start": "2026-07-01", "end": "2026-07-31"},
                                         "ride_driver": {"include": ["Sam Driver"]},
                                         "ride_status": {"include": ["Completed"]}}}),
        ("Which rides go to the hospital tomorrow?", None),  # a destination is free text: the model decides
    ],
)
def test_the_fast_path_understands_numbers_units_dates_and_people(question, expected):
    plan = collection_plan(question, collections()["transportationrequests"], dt.date(2026, 11, 30), LANG, SAM)
    if expected is None:
        assert plan is None
        return
    for key, value in expected.items():
        got = plan.get(key) if key != "filters" else plan["filters"]
        assert got == value, (key, got)


def test_a_model_plan_may_compare_and_aggregate_any_number_field():
    from app.nlu.request_ir import compile_request_ir, request_ir_from_plan

    q = "Average travel time of rides costing more than 40.5 dollars"
    plan = {"action": "aggregate", "entity": "ride", "aggregate": {"op": "avg", "field": "ride_travel_time"},
            "filters": {"ride_price": {"above": 40.5}}}  # fmt: skip
    _, compiled = compile_request_ir(request_ir_from_plan(plan, q), q)
    assert compiled["filters"] == {"ride_price": {"above": 40.5}} and compiled["aggregate"]["field"] == "ride_travel_time"


async def test_staff_are_told_a_field_their_tool_does_not_return_is_not_supported():
    repo, _ = _repo(["STAFF"])  # list_transport_requests returns no price
    with pytest.raises(NotSupported) as err:
        await repo.collection_rows(collection_of("ride"), None, "UTC", fields={"ride_price"})
    assert err.value.fields == ("Price",)


# ======================================================================== recorded values and staff ride fields
def test_recorded_values_let_the_fast_path_understand_destinations():
    spec = collections()["transportationrequests"]
    known = {"ride_destination": ["Dentist", "Hospital", "New Admission"]}
    plan = collection_plan("Which rides go to the hospital tomorrow?", spec, dt.date(2026, 11, 30), LANG, {}, known)
    assert plan["action"] == "list" and plan["filters"]["ride_destination"] == {"include": ["Hospital"]}
    avg = collection_plan("What's the average travel time for hospital trips?", spec, dt.date(2026, 11, 30), LANG, {}, known)
    assert avg["aggregate"] == {"op": "avg", "field": "ride_travel_time"}
    assert collection_plan("Rides to the airport", spec, dt.date(2026, 11, 30), LANG, {}, known) is None  # never recorded


async def test_a_destination_question_needs_no_model(settings):
    fake = FakeTranslator({})  # any model call fails the test
    service = QueryService(Repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle("How many rides to the hospital?", principal=ADMIN)
    assert r["tier"] == "direct" and r["response"]["count"] == 2 and fake.calls == []


async def test_recorded_values_come_from_run_query_for_admins_and_the_tool_for_staff():
    admin, sent = _repo(["ADMIN"])
    await admin.collection_values(collection_of("ride"))
    (tool, args), = [s for s in sent if s[0] == "run_query"]
    assert args["pipeline"][0] == {"$group": {"_id": None, "ride_destination": {"$addToSet": "$destinationType"}}}
    staff, sent = _repo(["STAFF"])
    assert await staff.collection_values(collection_of("ride")) == {"ride_destination": ["Hospital"]}
    assert not [t for t, _ in sent if t == "run_query"]


async def test_staff_may_ask_about_distance_travel_time_and_charge_but_never_price():
    repo, _ = _repo(["STAFF"])
    rows, _ = await repo.collection_rows(collection_of("ride"), None, "UTC",
                                         fields={"ride_distance", "ride_travel_time", "ride_complimentary"})  # fmt: skip
    assert rows  # supported: list_transport_requests returns them
    with pytest.raises(NotSupported):
        await repo.collection_rows(collection_of("ride"), None, "UTC", fields={"ride_price"})


# ======================================================================== the Transport permission, as the app stores it
from app.auth.identity import principal_from_caller  # noqa: E402


def _staff_with(transport: dict | None, child: dict | None) -> Principal:
    """A staff member whose accessPermissions (snf_mcp get_caller profile) hold this Transport page and child."""
    perms = []
    if transport is not None:
        perms.append({"name": "Transport", **transport, "isWrite": False,
                      "children": [{"name": "transport-requests", **child, "isWrite": False}] if child else []})  # fmt: skip
    return principal_from_caller({"c_name": "s-9", "groups": ["STAFF"], "facility_id": "FAC-A",
                                  "profile": {"name": "Sara", "active": True, "access_permissions": perms}})  # fmt: skip


@pytest.mark.parametrize(
    ("transport", "child", "may_ask"),
    [
        ({"allowed": True, "isRead": True}, {"allowed": True, "isRead": True}, True),
        ({"allowed": True, "isRead": True}, {"allowed": True, "isRead": False}, False),  # transport-requests not readable
        ({"allowed": True, "isRead": True}, {"allowed": False, "isRead": True}, False),  # transport-requests not allowed
        ({"allowed": True, "isRead": True}, None, False),  # no transport-requests entry
        ({"allowed": False, "isRead": False}, {"allowed": True, "isRead": True}, False),  # the Transport page is off
        (None, None, False),  # no Transport permission at all
    ],
)
async def test_staff_transport_questions_need_transport_requests_with_is_read(settings, transport, child, may_ask):
    staff = _staff_with(transport, child)
    service = QueryService(Repo(), FakeTranslator({}), settings)
    await service.refresh_vocabulary()
    r = await service.handle("How many rides are pending?", principal=staff)
    if may_ask:
        assert r["response"]["count"] == 1 and r["policy"]["policyCategory"] == "TRANSPORT_INTENT"
    else:
        assert r["policy"]["policyCategory"] == "ACCESS_DENIED" and r["tier"] == "auth"
        assert r["response"]["summaryText"] == "You don't have access to Transport requests in Shashi Care, so I can't answer that."


# ======================================================================== care conferences (careConferences)
SCHEDULE = Principal(kind="staff", id="s-3", facility_id="FAC-A", scope_key="s-3",
                     modules=frozenset({"schedule care conference", "care conference calendar"}))  # fmt: skip


@pytest.mark.parametrize(
    ("question", "count", "check"),
    [
        ("How many care conferences are scheduled?", 1, None),
        ("How many conferences were cancelled?", 1, None),
        ("How many conferences does Eleanor Vance have?", 2, None),  # ANY of a conference's residents
        ("How many conferences did Margaret Vance attend?", 1, None),  # a family member: family_N → the family field
        ("Conferences by resident", 3, ("Harold Finch", 2)),  # a conference with two residents is in both groups
        ("Conferences by format", 3, ("Zoom", 1)),  # the formats recorded (vocabulary)
        ("How many care plan meetings?", 2, None),  # a meeting type recorded
        ("How many conferences lasted more than 35 minutes?", 2, None),
        ("How many conferences next month?", 1, None),
    ],
)
async def test_care_conference_questions_are_answered_without_the_model(settings, question, count, check):
    fake = FakeTranslator({})  # any model call fails the test
    service = QueryService(Repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(question, principal=ADMIN)
    assert r["tier"] == "direct" and fake.calls == [], r["response"].get("summaryText")
    assert r["response"]["count"] == count and r["intent"]["category"] == "CARE_CONFERENCE_QUERY"
    if check:
        assert {b["label"]: b["count"] for b in r["response"]["breakdown"]}[check[0]] == check[1]


async def test_average_conference_length_and_the_people_shown():
    data = await run(entity="conference", action="aggregate", aggregate={"op": "avg", "field": "conference_duration"})
    assert data["aggregateValue"] == 43.33
    listed = await run(entity="conference", action="list", filters={"conference_care_team": {"include": ["Sam Driver"]}})
    assert listed["count"] == 1 and listed["residentsSample"][0]["conference_care_team"] == "Nurse Sarah Jenkins, RN, Sam Driver"


async def test_staff_need_schedule_care_conference_and_a_tool(settings):
    service = QueryService(Repo(), FakeTranslator({}), settings)
    await service.refresh_vocabulary()
    denied = await service.handle("How many care conferences are scheduled?", principal=STAFF_NONE)
    assert denied["policy"]["policyCategory"] == "ACCESS_DENIED" and "Care conferences" in denied["response"]["summaryText"]
    allowed = await service.handle("How many care conferences are scheduled?", principal=SCHEDULE)
    assert allowed["response"]["count"] == 1  # the in-memory source answers; snf_mcp staff need a tool (staff_tools.yaml)
    repo, _ = _repo(["STAFF"])
    with pytest.raises(NotSupported):  # no staff tool configured for care conferences yet
        await repo.collection_rows(collection_of("conference"), None, "UTC")


async def test_admins_read_conferences_with_every_person_joined():
    repo, sent = _repo(["ADMIN"])
    await repo.collection_rows(collection_of("conference"), (dt.date(2026, 12, 1), dt.date(2026, 12, 31)), "UTC")
    (tool, args), = [s for s in sent if s[0] == "run_query"]
    text = json.dumps(args["pipeline"])
    assert args["collection"] == "careConferences"
    for rel in ('"from": "residents", "localField": "residentCNames"', '"from": "familymembers", "localField": "familyMemberCNames"',
                '"from": "staffs", "localField": "careTeamCNames"', '"from": "staffs", "localField": "staffCName"'):
        assert rel in text
    assert "2026-12-01T00:00:00Z" in text and "2027-01-01T00:00:00Z" in text  # the asked days, on `date`


async def test_staff_read_conferences_through_list_care_conferences_by_date_range():
    repo, sent = _repo(["STAFF"], tools=("list_care_conferences",))
    spec = collection_of("conference")
    rows, scope = await repo.collection_rows(spec, None, "UTC")  # no days: the tool's next 7 days, and the answer says so
    assert scope == "in the next 7 days" and rows[0]["conference_resident"] == ["Eleanor Vance", "Harold Finch"]
    assert rows[0]["conference_date"] == "2026-12-03" and rows[0]["conference_host"] == "Dr Priya Raman"
    await repo.collection_rows(spec, (dt.date(2026, 7, 1), dt.date(2026, 7, 31)), "UTC")  # a month: ONE call
    calls = [a for t, a in sent if t == "list_care_conferences"]
    assert calls[-1]["start_date"] == "2026-07-01" and calls[-1]["end_date"] == "2026-07-31" and len(calls) == 2
    _, scope = await repo.collection_rows(spec, (dt.date(2026, 11, 30), None), "UTC")  # "upcoming": capped at 92 days
    assert calls_end(sent) == "2027-03-01" and scope == "from Nov 30, 2026 to Mar 1, 2027"  # 92 days
    with pytest.raises(NotSupported):
        await repo.collection_rows(spec, (dt.date(2026, 1, 1), dt.date(2026, 12, 31)), "UTC")  # a year: over 92 days
    assert not [t for t, _ in sent if t == "run_query"]


def calls_end(sent) -> str:
    return [a for t, a in sent if t == "list_care_conferences"][-1]["end_date"]


def _staff_with_conferences(page: dict | None) -> Principal:
    return principal_from_caller({"c_name": "s-8", "groups": ["STAFF"], "facility_id": "FAC-A",
                                  "profile": {"name": "Sara", "active": True,
                                              "access_permissions": [page] if page else []}})  # fmt: skip


def _page(allowed: bool, is_read: bool) -> dict:  # the user's own record shape (2026-11-30)
    return {"name": "schedule-care-conference", "allowed": allowed, "isRead": is_read, "isWrite": False, "children": [
        {"name": "care-conference-reports", "allowed": True, "isRead": True, "isWrite": False},
        {"name": "care-conference-calendar", "allowed": True, "isRead": True, "isWrite": False}]}  # fmt: skip


@pytest.mark.parametrize(
    ("page", "may_ask"),
    [(_page(True, True), True), (_page(True, False), False), (_page(False, True), False), (None, False)],
)
async def test_staff_conference_questions_need_schedule_care_conference_with_is_read(settings, page, may_ask):
    service = QueryService(Repo(), FakeTranslator({}), settings)
    await service.refresh_vocabulary()
    r = await service.handle("How many care conferences are scheduled?", principal=_staff_with_conferences(page))
    if may_ask:
        assert r["response"]["count"] == 1 and r["policy"]["policyCategory"] == "CARE_CONFERENCE_INTENT"
    else:
        assert r["policy"]["policyCategory"] == "ACCESS_DENIED" and r["tier"] == "auth"
        assert r["response"]["summaryText"] == "You don't have access to Care conferences in Shashi Care, so I can't answer that."


# ======================================================================== chat: conversations and messages
MESSAGING = Principal(kind="staff", id="s-4", facility_id="FAC-A", scope_key="s-4", modules=frozenset({"messages"}))


@pytest.mark.parametrize(
    ("question", "count", "category"),
    [
        ("How many conversations are there?", 3, "CONVERSATION_QUERY"),
        ("How many group chats?", 1, "CONVERSATION_QUERY"),
        ("How many conversations does Eleanor Vance have?", 1, "CONVERSATION_QUERY"),  # a resident in it
        ("How many unread conversations?", 2, "CONVERSATION_QUERY"),  # last message sent / delivered, not read
        ("How many conversations had a message last month?", 1, "CONVERSATION_QUERY"),
        ("How many messages were sent this month?", 3, "MESSAGE_QUERY"),
        ("How many unread messages?", 2, "MESSAGE_QUERY"),
        ("How many messages from residents?", 2, "MESSAGE_QUERY"),
        ("How many messages did Harold Finch send?", 1, "MESSAGE_QUERY"),  # a resident as the sender
        ("How many messages have attachments?", 2, "MESSAGE_QUERY"),
        ("Messages by sender", 4, "MESSAGE_QUERY"),
    ],
)
async def test_chat_questions_are_answered_without_the_model(settings, question, count, category):
    fake = FakeTranslator({})  # any model call fails the test
    service = QueryService(Repo(), fake, settings)
    await service.refresh_vocabulary()
    r = await service.handle(question, principal=ADMIN)
    assert r["tier"] == "direct" and fake.calls == [], r["response"].get("summaryText")
    assert r["response"]["count"] == count and r["intent"]["category"] == category


def _staff_with_messages(page: dict | None) -> Principal:
    return principal_from_caller({"c_name": "s-7", "groups": ["STAFF"], "facility_id": "FAC-A",
                                  "profile": {"name": "Sara", "active": True,
                                              "access_permissions": [page] if page else []}})  # fmt: skip


@pytest.mark.parametrize(
    ("page", "may_ask"),
    [({"name": "Messages", "allowed": True, "isRead": True, "isWrite": False, "children": []}, True),
     ({"name": "Messages", "allowed": True, "isRead": False, "isWrite": False, "children": []}, False),
     ({"name": "Messages", "allowed": False, "isRead": True, "isWrite": False, "children": []}, False),
     (None, False)],
)
async def test_staff_chat_questions_need_messages_with_is_read(settings, page, may_ask):
    service = QueryService(Repo(), FakeTranslator({}), settings)
    await service.refresh_vocabulary()
    r = await service.handle("How many group chats?", principal=_staff_with_messages(page))
    if may_ask:
        assert r["response"]["count"] == 1 and r["policy"]["policyCategory"] == "CONVERSATION_INTENT"
    else:
        assert r["policy"]["policyCategory"] == "ACCESS_DENIED"
        assert r["response"]["summaryText"] == "You don't have access to Messages in Shashi Care, so I can't answer that."


MY_CONVERSATION = {"type": "DIRECT", "group_name": None, "with_names": ["Eleanor Vance"], "with_roles": ["RESIDENT"],
                   "resident_names": ["Eleanor Vance"], "staff_names": [], "participant_count": 2,
                   "last_message_at": "2026-11-08 10:00", "last_sender": "Eleanor Vance", "last_sender_role": "RESIDENT",
                   "last_message_status": "DELIVERED", "last_has_attachments": False, "unread_count": 3, "active": True}  # fmt: skip


async def test_staff_see_only_their_own_conversations_and_no_messages():
    repo, sent = _repo(["STAFF"], tools=("list_my_conversations",))

    async def call(tool, args):
        sent.append((tool, args))
        return {"get_caller": {"c_name": "u", "groups": ["STAFF"], "facility_id": "fac-1", "profile": None},
                "list_my_conversations": {"conversations": [MY_CONVERSATION], "has_more": False}}[tool]  # fmt: skip

    repo._call = call
    rows, scope = await repo.collection_rows(collection_of("chat"), (dt.date(2026, 11, 1), dt.date(2026, 11, 30)), "UTC")
    assert scope == "you take part in" and rows[0]["chat_resident"] == ["Eleanor Vance"] and rows[0]["chat_unread"] == 3
    assert rows[0]["chat_last_message"] == "2026-11-08" and [t for t, _ in sent].count("list_my_conversations") == 1
    with pytest.raises(NotSupported):  # message-level questions: no staff tool
        await repo.collection_rows(collection_of("message"), None, "UTC")


async def test_admin_chat_pipelines_never_ask_for_what_was_said():
    repo, sent = _repo(["ADMIN"])
    await repo.collection_rows(collection_of("message"), None, "UTC")
    await repo.collection_rows(collection_of("chat"), None, "UTC")
    for _, args in [s for s in sent if s[0] == "run_query"]:
        projected = next(st["$project"] for st in args["pipeline"] if "$project" in st)
        assert not {"content", "dataKey", "lastMessage.preview"} & set(projected), projected
    text = json.dumps([a for t, a in sent if t == "run_query"])
    assert '"localField": "participants.cName"' in text and '"localField": "senderCName"' in text
