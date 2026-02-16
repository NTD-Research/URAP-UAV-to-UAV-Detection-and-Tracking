#!/usr/bin/env python
import os

# NOTE: In the AIcrowd grading environment `aicrowd_api` is available and used to
# emit progress events. For local runs we allow this dependency to be missing.
try:
    import aicrowd_api  # type: ignore
except Exception:  # pragma: no cover
    aicrowd_api = None

########################################################################
# Instantiate Event Notifier (or a no-op fallback for local runs)
########################################################################
if aicrowd_api is not None:
    aicrowd_events = aicrowd_api.events.AIcrowdEvents()
else:  # pragma: no cover
    class _NoOpEvents:
        AICROWD_EVENT_INFO = "info"
        AICROWD_EVENT_SUCCESS = "success"
        AICROWD_EVENT_ERROR = "error"

        def register_event(self, *args, **kwargs):
            return None

    aicrowd_events = _NoOpEvents()


def execution_start():
    ########################################################################
    # Register Evaluation Start event
    ########################################################################
    aicrowd_events.register_event(
                event_type=aicrowd_events.AICROWD_EVENT_INFO,
                message="execution_started",
                payload={
                    "event_type": "airborne_detection:execution_started"
                    }
                )

def execution_running():
    ########################################################################
    # Register Evaluation Start event
    ########################################################################
    aicrowd_events.register_event(
                event_type=aicrowd_events.AICROWD_EVENT_INFO,
                message="execution_progress",
                payload={
                    "event_type": "airborne_detection:execution_progress",
                    "progress": 0.0
                    }
                )


def execution_progress(progress):
    ########################################################################
    # Register Evaluation Progress event
    ########################################################################
    aicrowd_events.register_event(
                event_type=aicrowd_events.AICROWD_EVENT_INFO,
                message="execution_progress",
                payload={
                    "event_type": "airborne_detection:execution_progress",
                    "progress" : progress
                    }
                )

def execution_success():
    ########################################################################
    # Register Evaluation Complete event
    ########################################################################
    predictions_output_path = os.getenv("PREDICTIONS_OUTPUT_PATH", False)

    aicrowd_events.register_event(
                event_type=aicrowd_events.AICROWD_EVENT_SUCCESS,
                message="execution_success",
                payload={
                    "event_type": "airborne_detection:execution_success",
                    "predictions_output_path" : predictions_output_path
                    },
                blocking=True
                )

def execution_error(error):
    ########################################################################
    # Register Evaluation Complete event
    ########################################################################
    aicrowd_events.register_event(
                event_type=aicrowd_events.AICROWD_EVENT_ERROR,
                message="execution_error",
                payload={ #Arbitrary Payload
                    "event_type": "airborne_detection:execution_error",
                    "error" : error
                    },
                blocking=True
                )

def is_grading():
    return os.getenv("AICROWD_IS_GRADING", False)
