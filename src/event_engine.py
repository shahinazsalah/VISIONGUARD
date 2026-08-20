import json
import time
import os
from datetime import datetime


class AdvancedEventEngine:

    def __init__(self):

        print(
            "🔄 Initializing Advanced Event "
            "Intelligence Engine..."
        )

        self.active_events = {}

    def process_event(
        self,
        person_id,
        behavior,
        weapon_detected,
        confidence,
        bbox,
        segmentation_info=None
    ):

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        current_time = time.time()

        # ----------------------------------------------------
        # Threat Severity
        # ----------------------------------------------------

        if (
            weapon_detected
            and behavior == "Fighting"
        ):
            severity = "CRITICAL"

        elif weapon_detected:
            severity = "CRITICAL"

        elif (
            behavior == "Fighting"
            and confidence >= 0.70
        ):
            severity = "HIGH"

        elif behavior in [
            "Fighting",
            "Robbery",
            "Stealing"
        ]:
            severity = "MEDIUM"

        else:
            severity = "LOW"

        # ----------------------------------------------------
        # Deduplication Key
        # ----------------------------------------------------

        active_key = (
            f"{person_id}-{behavior}"
        )

        # ----------------------------------------------------
        # Existing Event
        # ----------------------------------------------------

        if active_key in self.active_events:

            event = self.active_events[
                active_key
            ]

            event["last_seen"] = timestamp

            event["duration"] = round(
                current_time
                - event["_start_timestamp"],
                2
            )

            event["confidence"] = max(
                event["confidence"],
                float(confidence)
            )

            event["bounding_box"] = [
                int(x)
                for x in bbox
            ]

            event["weapon_detected"] = bool(
                weapon_detected
                or event["weapon_detected"]
            )

            if severity == "CRITICAL":
                event["severity"] = (
                    "CRITICAL"
                )

            elif (
                severity == "HIGH"
                and
                event["severity"] != "CRITICAL"
            ):
                event["severity"] = "HIGH"

            event[
                "segmentation_active"
            ] = bool(
                segmentation_info is not None
                or
                event[
                    "segmentation_active"
                ]
            )

            if segmentation_info:
                event[
                    "segmentation_info"
                ] = segmentation_info

            return event

        # ----------------------------------------------------
        # New Event
        # ----------------------------------------------------

        event_id = (
            f"EVT-{int(current_time)}"
            f"-{person_id}"
        )

        event_data = {

            "event_id":
                event_id,

            "start_time":
                timestamp,

            "last_seen":
                timestamp,

            "duration":
                0.0,

            "_start_timestamp":
                current_time,

            "person_id":
                int(person_id),

            "behavior":
                behavior,

            "weapon_detected":
                bool(weapon_detected),

            "confidence":
                float(confidence),

            "severity":
                severity,

            "bounding_box":
                [
                    int(x)
                    for x in bbox
                ],

            "segmentation_active":
                bool(
                    segmentation_info
                    is not None
                )
        }

        if segmentation_info:
            event_data[
                "segmentation_info"
            ] = segmentation_info

        self.active_events[
            active_key
        ] = event_data

        return event_data

    def export_events_json(
        self,
        output_path=(
            "events/event_history/"
            "advanced_event_history.json"
        )
    ):

        directory = os.path.dirname(
            output_path
        )

        if directory:
            os.makedirs(
                directory,
                exist_ok=True
            )

        clean_events = []

        for event in (
            self.active_events.values()
        ):

            clean_event = dict(event)

            clean_event.pop(
                "_start_timestamp",
                None
            )

            clean_events.append(
                clean_event
            )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                clean_events,
                f,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"✅ Exported "
            f"{len(clean_events)} intelligent "
            f"events to {output_path}"
        )


if __name__ == "__main__":

    engine = AdvancedEventEngine()

    sample_event = engine.process_event(
        person_id=4,
        behavior="Fighting",
        weapon_detected=True,
        confidence=0.947,
        bbox=[
            100,
            100,
            300,
            400
        ],
        segmentation_info={
            "status": "mask_generated"
        }
    )

    print(
        json.dumps(
            sample_event,
            indent=4
        )
    )

    engine.export_events_json()