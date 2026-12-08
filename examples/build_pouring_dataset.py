"""Build the LeRobot dataset from the pouring demonstration of December 8, 2026
(ETVision 1.0.12 with AI LMOT and a stationary scene camera; ET3Space off).

    python examples/build_pouring_dataset.py <folder with the recording> <output folder>

One recording, six episodes: three pours, and between them the mug moved a little closer to the
participant, then the thermos pushed back toward its first spot and the mug moved back to where it
was. The hand going back to rest after the last pour belongs to no episode and stays in the
full-rate files. The camera videos
are taken as ETVision recorded them: the head camera video (<stem>_Scene.wmv) with the gaze cursor
and the AI LMOT object outlines and names that ETVision draws into it, and the stationary camera
video (<stem>_SSC.wmv), into which ETVision draws nothing without ET3Space.

Needs ffmpeg and `pip install lerobot`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from argus_gaze.lerobot_export import gaze_table, write_lerobot_recordings  # noqa: E402

src, out = Path(sys.argv[1]), Path(sys.argv[2])
STEM = "BW13_2026_12_8_11_8_4"
TASKS = {0: "Pour water from the thermos into the mug.",
         1: "Move the mug a little closer to you.",
         2: "Move the mug back to where it was.",
         3: "Push the thermos back toward where it was."}
# (task, start, end) in seconds of the recording, read frame by frame from the stationary camera
# video: a pour runs from the hands at rest (or leaving the mug) to the hand leaving the thermos
# set down; a move runs from the hand leaving one object to the hand leaving the object it moved
SEGMENTS = [(0, 0.0, 11.0), (1, 11.0, 14.5), (0, 14.5, 25.2), (3, 25.2, 27.3), (2, 27.3, 29.0), (0, 29.0, 39.0)]

METADATA = {
    "field_specification": "Argus gaze field specification, draft v0.2 (October 30, 2026), with proposed additions: "
                           "workcell_camera_point, head_camera_point, gaze_object_box, gaze_in_box and device_time.",
    "recording": {"date": "2026-12-08", "file": STEM, "etvision_version": "1.0.12.0", "et3space": False,
                  "position_units_on_etvision": "centimeters", "gaze_rate_hz": 180},
    "frames": {
        "scene_camera": "Without ET3Space, eye positions and directions are in the frame of the head-mounted scene "
                        "camera: origin at the lens, x along the optical axis, y to the wearer's right, z down "
                        "(ETVision Manual, appendix C), in metres. It moves with the head.",
        "head_camera_image": "head_camera_point and gaze_object_box are in pixels of the 1280 x 720 head camera "
                             "image, origin at the top left, u to the right, v down. The stored video is "
                             "640 x 360: halve the pixel values to draw on it.",
        "gaze_in_box": "Position of the point of gaze within the box of the object looked at, as a fraction of the "
                       "box width and height from its left and top edges.",
    },
    "units": {"position": "m", "direction": "unit vector", "angle": "rad", "time": "s",
              "pupil_diameter": "as set on ETVision (millimetres by default)", "image": "pixels of 1280 x 720"},
    "sampling": "Each dataset frame takes the ETVision sample nearest to the frame time. The full-rate stream is in "
                "extras/gaze_full_rate.parquet and every recognized object of every sample is in "
                "extras/ai_objects_full_rate.parquet.",
    "validity": "valid = 1 when both the pupil and the corneal reflection of that eye are found. Fields from an "
                "invalid eye are NaN. head_camera_point, gaze_object_box and gaze_in_box are NaN while neither eye "
                "is valid (ETVision holds the last point of gaze through a blink); gaze_object is kept as ETVision "
                "reported it.",
    "ai_lmot": {
        "model": "Trained by Argus Science with AIObjectTraining on the two objects in this recording.",
        "object_types": {"1": "mug", "2": "thermos"},
        "names_drawn_in_the_images": {"1": "Mug", "2": "Thermos"},
    },
    "cameras": {
        "workcell_camera": "Stationary Scene Camera above the table, looking down: the view a robot's overhead camera "
                           "would have. Recorded with the gaze data at 1280 x 720 and about 30 fps (variable); "
                           "resampled to 30 fps and 640 x 360. Without ET3Space ETVision draws nothing into it and "
                           "gives no point of gaze on it, so workcell_camera_point is NaN.",
        "head_camera": "ETVision head-mounted scene camera, the participant's view. Recorded at 1280 x 720, 30 fps; "
                       "resized to 640 x 360. As ETVision recorded it, with the gaze cursor and the AI LMOT object "
                       "outlines and names drawn in; the same values are in the data fields.",
    },
    "between_episodes": "39.0 s to the end: the hand goes back to rest. These samples are in the full-rate files "
                        "with episode_index -1.",
    "surfaces": None,
}

table = gaze_table(str(src / (STEM + ".csv")))
recording = dict(name=STEM, table=table, segments=SEGMENTS,
                 videos={"workcell_camera": str(src / (STEM + "_SSC.wmv")),
                         "head_camera": str(src / (STEM + "_Scene.wmv"))})
write_lerobot_recordings([recording], TASKS, str(out), repo_id="argus-science/ai-lmot-pouring",
                         metadata=METADATA)
print("dataset written to", out)
