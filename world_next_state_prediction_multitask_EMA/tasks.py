"""MIMIC-IV task defaults shared by training and evaluation."""
from dataclasses import dataclass
import os
from pathlib import Path


DATASET_ROOT = Path("/home/a1866823/Project/Dataset/MIMIC-IV")


@dataclass(frozen=True)
class Task:
    name: str
    export_task: str
    timeline_dir: str
    hours: int
    num_labels: int = 1
    allow_short_stays: bool = False

    @property
    def cache_name(self):
        return "ihm48" if self.name == "ihm" else self.name

    @property
    def index_cache(self):
        return f"runs/data_cache/{self.cache_name}_index.json"

    @property
    def patient_cache(self):
        return f"runs/data_cache/{self.cache_name}_patients"


TASKS = {task.name: task for task in (
    Task("ihm", "ihm", "longitudinal_timelines", 48),
    Task("los_3d", "los", "longitudinal_los_timelines", 48),
    Task("phenotyping_72h", "phenotyping", "longitudinal_phenotyping_72h_timelines", 72,
         num_labels=25, allow_short_stays=True),
)}
IHM = TASKS["ihm"]


def add_task_arguments(parser):
    parser.add_argument("--task", choices=TASKS, default=IHM.name,
                        help="Downstream clinical task: ihm (48h), los_3d (48h), or phenotyping_72h (72h)")
    parser.add_argument("--data-root", help="Preprocessed dataset directory containing train/val/test .pkl files")
    parser.add_argument("--image-timeline-dir", help="CXR timeline metadata directory grouped by split and patient_id")
    parser.add_argument("--index-cache", help="JSON path caching stay eligibility metadata")
    parser.add_argument("--output", help="Output directory for checkpoints, manifest, and metrics")


def set_task_defaults(args, *, suffix=""):
    task = TASKS[args.task]
    if args.data_root is None:
        args.data_root = str(DATASET_ROOT / f"longitudinal_mimic4_{task.name}_preprocessed")
    if args.image_timeline_dir is None:
        args.image_timeline_dir = str(DATASET_ROOT / task.timeline_dir)
    if args.index_cache is None:
        args.index_cache = task.index_cache
    if args.output is None:
        job = os.environ.get("SLURM_JOB_ID")
        run = f"world_next_state_prediction_multitask_ema_{task.name}{suffix}"
        args.output = f"runs/{run}_{job}" if job else f"runs/{run}"
