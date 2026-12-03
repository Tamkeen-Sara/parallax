"""Create the blind ground truth project in CVAT, the annotator accounts, and test the export (tasks T1 and T2).

    python scripts/gt/setup_cvat.py --credentials runs/cvat_credentials.txt --create-users tamkeen,sana,furqan
    python scripts/gt/setup_cvat.py --credentials runs/cvat_credentials.txt --test-video data/avenue/testing_videos/01.avi

The credentials file holds CVAT_USERNAME and CVAT_PASSWORD of the administrator. The project is created from
configs/annotation/cvat/gt_v0_2.json. The export test creates a task from a public video, draws one hand written
person track with every attribute plus an object, an ignore box and the two tags, exports the task, checks that every
attribute came back, and deletes the task again so that nothing but human labels ever stays in gt-blind. No model
output is involved anywhere.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from parallax.pipelines.annotation.cvat import CvatClient, CvatError, xml_text_from_export  # noqa: E402
from parallax.pipelines.gt.labels import gt_labels  # noqa: E402

PROJECT = "gt-blind"
TEST_TASK = "gt-export-test"
IMAGES_FORMAT = "CVAT for images 1.1"


def read_credentials(path: Path) -> tuple[str, str]:
    values = dict(line.strip().split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    return values["CVAT_USERNAME"], values["CVAT_PASSWORD"]


def find_project(client: CvatClient) -> int | None:
    rows = client._send("GET", "/api/projects", params={"search": PROJECT, "page_size": 50}).json().get("results", [])
    return next((int(r["id"]) for r in rows if r["name"] == PROJECT), None)


def ensure_project(client: CvatClient) -> int:
    pid = find_project(client)
    if pid is None:
        pid = int(client._send("POST", "/api/projects", json={"name": PROJECT, "labels": gt_labels()}).json()["id"])
        print(f"created project {PROJECT} (id {pid}) from the v0.2 labels")
    else:
        have = {lab["name"] for lab in client._send("GET", "/api/labels", params={"project_id": pid, "page_size": 50}).json()["results"]}
        missing = {lab["name"] for lab in gt_labels()} - have
        if missing:
            raise CvatError(f"project {PROJECT} exists without the labels {sorted(missing)}; fix or remove it by hand")
        print(f"project {PROJECT} already exists (id {pid}) with the v0.2 labels")
    return pid


def create_users(names: list[str], out: Path) -> None:
    """Make ordinary accounts (not administrators), so nobody can open another person's blind copy of a clip."""
    lines = []
    for name in names:
        password = secrets.token_urlsafe(12)
        code = (
            # CVAT replaces Django's user model with its own, so it is looked up rather than imported.
            "from django.contrib.auth import get_user_model\n"
            "from django.contrib.auth.models import Group\n"
            f"u, created = get_user_model().objects.get_or_create(username={name!r})\n"
            "if created:\n"
            f"    u.set_password({password!r}); u.save()\n"
            "g, _ = Group.objects.get_or_create(name='user'); u.groups.add(g)\n"
            "print('created' if created else 'exists')\n"
        )
        # The server container is always called cvat_server, whether CVAT was started from its own clone or from this repository.
        proc = subprocess.run(["docker", "exec", "-i", "cvat_server", "python3", "manage.py", "shell", "-c", code], capture_output=True, text=True)
        if proc.returncode != 0:
            raise CvatError(f"could not create user {name}: {proc.stderr.strip()[-300:]}")
        state = proc.stdout.strip().splitlines()[-1]
        if state == "created":
            lines.append(f"{name} {password}")
        print(f"user {name}: {state}")
    if lines:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"new passwords written to {out} (keep local, give each person theirs)")


def labels_by_name(client: CvatClient, task_id: int) -> dict[str, dict]:
    rows = client._send("GET", "/api/labels", params={"task_id": task_id, "page_size": 50}).json()["results"]
    return {r["name"]: r for r in rows}


def sample_value(attr: dict, spec: dict) -> str:
    """A non default value for each attribute, so the export check cannot pass on defaults alone."""
    if spec["input_type"] == "select":
        values = spec["values"]
        return values[-1] if values[-1] != spec["default_value"] else values[0]
    if spec["input_type"] == "number":
        return "7"
    return f"test_{attr['name']}"


def attributes_for(label: dict, spec: dict, mutable: bool | None) -> list[dict]:
    specs = {a["name"]: a for a in spec["attributes"]}
    return [{"spec_id": a["id"], "value": sample_value(a, specs[a["name"]])} for a in label["attributes"]
            if mutable is None or specs[a["name"]]["mutable"] is mutable]


def test_export(client: CvatClient, project_id: int, video: Path, keep: bool) -> int:
    specs = {lab["name"]: lab for lab in gt_labels()}
    task_id = int(client._send("POST", "/api/tasks", json={"name": TEST_TASK, "project_id": project_id}).json()["id"])
    try:
        client.upload_video(task_id, video)
        labels = labels_by_name(client, task_id)
        box = {"type": "rectangle", "outside": False, "occluded": False, "z_order": 0, "rotation": 0}
        person = labels["person"]
        track = {"frame": 0, "label_id": person["id"], "group": 0, "source": "manual", "attributes": attributes_for(person, specs["person"], False),
                 "shapes": [{**box, "frame": 0, "points": [50, 60, 110, 200], "attributes": attributes_for(person, specs["person"], True)},
                            {**box, "frame": 20, "points": [60, 60, 120, 200], "attributes": attributes_for(person, specs["person"], True)}]}
        shapes = []
        for name, points in (("object", [200, 200, 240, 240]), ("ignore", [300, 40, 340, 100])):
            shapes.append({**box, "frame": 0, "label_id": labels[name]["id"], "group": 0, "source": "manual", "points": points,
                           "attributes": attributes_for(labels[name], specs[name], None), "elements": []})
        tags = [{"frame": 0, "label_id": labels[n]["id"], "group": 0, "source": "manual", "attributes": attributes_for(labels[n], specs[n], None)}
                for n in ("scene", "notable")]
        client._send("PATCH", f"/api/tasks/{task_id}/annotations", params={"action": "create"},
                     json={"version": 0, "tracks": [track], "shapes": shapes, "tags": tags})

        video_xml = xml_text_from_export(client.export_annotations(task_id, "CVAT for video 1.1"))
        images_xml = xml_text_from_export(client.export_annotations(task_id, IMAGES_FORMAT))
        failures = 0
        for name, spec in specs.items():
            for attr in spec["attributes"]:
                needle = f'name="{attr["name"]}">{sample_value(attr, attr)}<'
                where = [fmt for fmt, xml in (("video", video_xml), ("images", images_xml)) if needle in xml]
                expected = "images" if spec["type"] == "tag" else "video"
                if expected not in where:
                    failures += 1
                    print(f"  MISSING {name}.{attr['name']} in the {expected} export")
        total = sum(len(s["attributes"]) for s in specs.values())
        tags_in_video = "<tag " in video_xml
        print(f"export check: {total - failures} of {total} attributes came back with their values")
        print(f"tags (scene, notable) are {'present' if tags_in_video else 'NOT present'} in the 'CVAT for video 1.1' export")
        return failures
    finally:
        if not keep:
            client._send("DELETE", f"/api/tasks/{task_id}")
            print(f"test task {task_id} deleted, so {PROJECT} holds no machine written labels")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--credentials", type=Path, default=Path("runs/cvat_credentials.txt"))
    ap.add_argument("--create-users", default="", help="comma separated user names to create as ordinary users")
    ap.add_argument("--users-out", type=Path, default=Path("runs/gt/cvat_users.txt"))
    ap.add_argument("--test-video", type=Path, help="a public video for the export test (never campus footage)")
    ap.add_argument("--keep-test-task", action="store_true")
    ap.add_argument("--write-labels", type=Path, help="only write the label JSON and exit")
    args = ap.parse_args()
    if args.write_labels:
        args.write_labels.write_text(json.dumps(gt_labels(), indent=2) + "\n", encoding="utf-8")
        return 0
    user, password = read_credentials(args.credentials)
    client = CvatClient(args.url, user, password)
    try:
        pid = ensure_project(client)
        if args.create_users:
            create_users([n.strip() for n in args.create_users.split(",") if n.strip()], args.users_out)
        if args.test_video:
            return 1 if test_export(client, pid, args.test_video, args.keep_test_task) else 0
    except CvatError as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
