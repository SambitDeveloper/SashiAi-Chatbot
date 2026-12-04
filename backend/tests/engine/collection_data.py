"""Shared fictional data for the collection follow-up / routing tests: transport requests and care conferences of the
fixture residents (tests/data), stored as the Care App stores them (relations joined under their names) with UTC
instants. Facility time zone America/New_York; the pinned test "today" is 2026-11-09 (Monday, EST = UTC-5)."""

from datetime import datetime
from zoneinfo import ZoneInfo

from app.data.memory_repository import MemoryResidentRepository
from tests.conftest import PinnedDateSettings

TZ = "America/New_York"


def utc(local: str) -> dict:
    """'2026-11-09 22:30' facility time → the UTC instant the Care App stores."""
    moment = datetime.strptime(local, "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(TZ)).astimezone(ZoneInfo("UTC"))
    return {"$date": moment.strftime("%Y-%m-%dT%H:%M:%SZ")}


def ride(first, last, unit, status, dest, local, round_trip, driver=None, price=None, address=None):
    doc = {"status": status, "destinationType": dest, "address": address or f"{dest} St", "roundTrip": round_trip,
           "appointmentStartTime": utc(local), "pickupTime": utc(local), "isComplimentary": False,
           "resident": [{"firstName": first, "lastName": last, "unitNo": unit}],
           "driver": [{"name": driver}] if driver else []}
    if price is not None:
        doc["price"] = price
    return doc


def conference(status, day, start, minutes, kind, where, residents, host, location=None, family=(), team=()):
    doc = {"status": status, "date": utc(f"{day} 00:00"), "startTime": start, "duration": minutes, "meetingType": kind,
           "where": where, "residents": [{"firstName": f, "lastName": la} for f, la in residents],
           "family": [{"name": n} for n in family], "team": [{"name": n} for n in team], "host": [{"name": host}]}
    if location:
        doc["location"] = location
    return doc


EV, AP, HF = ("Eleanor", "Vance"), ("Arthur", "Pendleton"), ("Harold", "Finch")
RIDES = [
    ride(*EV, "MC-101", "Pending", "Hospital", "2026-11-09 10:00", True, address="St Mary Hospital"),        # R1 today
    ride(*EV, "MC-101", "Completed", "Dentist", "2026-11-05 14:00", False, "Sam Driver"),                     # R2
    ride(*AP, "MC-104", "Approved", "Hospital", "2026-11-09 11:30", True, "Sam Driver"),                      # R3 today
    ride(*AP, "MC-104", "Pending", "Shopping", "2026-11-10 10:00", False),                                    # R4 tomorrow
    ride(*HF, "MC-112", "Approved", "Hospital", "2026-11-09 22:30", False, "Rita Gomez"),                     # R5 today, UTC tomorrow
    ride(*HF, "MC-112", "Completed", "Pharmacy", "2026-11-08 09:00", False, "Rita Gomez"),                    # R6 yesterday
    ride(*HF, "MC-112", "Pending", "Dentist", "2026-11-12 09:00", True),                                      # R7 this week
    ride(*AP, "MC-104", "Approved", "Eye Clinic", "2026-11-13 13:00", False),                                 # R8 no driver
]
# expected answers, from the documents above (facility-local days)
TODAY_RIDES = 3  # R1, R3, R5 (22:30 local = next day in UTC)
PENDING = 3  # R1, R4, R7
PENDING_ROUND_TRIPS = 2  # R1, R7
OPEN_WITHOUT_DRIVER = 4  # R1, R4, R7 (Pending) + R8 (Approved)
UPCOMING = 6  # R1, R3, R4, R5, R7, R8
NOV_8_TO_9 = 4  # R6, R1, R3, R5
CONFERENCES = [
    conference("SCHEDULED", "2026-11-09", "10:00", 30, "Care Plan", "In Person", [EV], "Priya Raman", "Room A",
               family=["Margaret Vance"], team=["Nurse Sarah Jenkins, RN"]),                                  # C1 today
    conference("SCHEDULED", "2026-11-09", "15:30", 45, "Quarterly Review", "Zoom", [HF], "Owen Hart"),        # C2 today
    conference("COMPLETED", "2026-11-02", "11:00", 40, "Quarterly Review", "In Person", [EV], "Priya Raman", "Room B"),
    conference("SCHEDULED", "2026-11-10", "09:30", 60, "Admission", "In Person", [AP], "Owen Hart", "Room B"),  # C4
]


class CollectionRepo(MemoryResidentRepository):
    collection_documents = {"transportationrequests": RIDES, "careConferences": CONFERENCES}


def settings(**kw):
    return PinnedDateSettings(_env_file=None, environment="test", rate_limit_per_minute=1000, topic_gate_enabled=False,
                              semantic_router_enabled=False, app_timezone=TZ, **kw)  # fmt: skip
