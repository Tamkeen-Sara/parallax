# CVAT hosting for the ground truth sprint

One machine runs CVAT and all three annotators use it from their own browsers. Prefer the lab workstation, because it
stays on and holds the footage. CVAT version v2.82.0 is the version tested with these steps.

No serverless or auto annotation component is installed on this instance. Do not add CVAT's
`components/serverless/docker-compose.serverless.yml`, Nuclio, SAM or any detector function. This is a
contamination rule: the ground truth is made by people only.

## 1. Install Docker (host only)

- Windows: install Docker Desktop, start it, and give it at least 6 GB of memory (Settings, Resources). Stop other
  heavy containers first, for example the local AI model containers.
- Linux: install Docker Engine and the Compose plugin from docs.docker.com, then add your user to the `docker` group.

## 2. Clone CVAT and set the host address

`CVAT_HOST` is the address the other laptops will type. On the same Wi-Fi use the host's IPv4 address
(`ipconfig` on Windows, `ip -4 addr` on Linux). On different networks use its Tailscale address (section 6).

Windows PowerShell:

```powershell
git clone --branch v2.82.0 --depth 1 https://github.com/cvat-ai/cvat.git C:\cvat
cd C:\cvat
$env:CVAT_HOST = "192.168.1.20"      # the host's address
$env:CVAT_VERSION = "v2.82.0"
docker compose up -d
```

Linux:

```bash
git clone --branch v2.82.0 --depth 1 https://github.com/cvat-ai/cvat.git ~/cvat
cd ~/cvat
export CVAT_HOST=192.168.1.20
export CVAT_VERSION=v2.82.0
docker compose up -d
```

The first start downloads several gigabytes and takes a few minutes. Once CVAT answers, open
`http://<CVAT_HOST>:8080`. When `CVAT_HOST` is set, CVAT answers only on that address and no longer on `localhost`.
Set the same variable again before every `docker compose up -d`.

On Windows, allow other laptops through the firewall (PowerShell run as administrator):

```powershell
New-NetFirewallRule -DisplayName "CVAT 8080" -Direction Inbound -LocalPort 8080 -Protocol TCP -Action Allow
```

The repository also has `docker-compose.cvat.yml`, which pulls the same version, if you prefer to start CVAT from
the project folder (set `CVAT_HOST` the same way).

## 3. Create the administrator account

```bash
docker exec -it cvat_server python3 manage.py createsuperuser
```

Save the name and password in a local file such as `runs/cvat_credentials.txt` with two lines,
`CVAT_USERNAME=...` and `CVAT_PASSWORD=...`. That folder is git ignored. Never commit it.

## 4. Create the project and the three users

From the project folder, with the environment activated:

```bash
python scripts/gt/setup_cvat.py --url http://<CVAT_HOST>:8080 --credentials runs/cvat_credentials.txt \
    --create-users tamkeen,sana,furqan
```

This creates project `gt-blind` from `configs/annotation/cvat/gt_v0_2.json` and three ordinary accounts, and writes
their passwords to `runs/gt/cvat_users.txt`. Give each person their own password privately. They are ordinary users,
not administrators, so nobody can open another person's copy of a double labelled clip.

Optional check of the whole export path with a public video (never campus footage). It creates a test task, checks
that every attribute comes back, and deletes the task again:

```bash
python scripts/gt/setup_cvat.py --url http://<CVAT_HOST>:8080 --test-video data/avenue/testing_videos/11.avi
```

## 5. Daily use

- The tooling owner creates each task inside project `gt-blind` from a cut clip, names it with the item id, and
  assigns its job to the annotator (job page, Assignee). Never import annotations into a `gt-blind` task.
- Annotators open `http://<CVAT_HOST>:8080`, sign in and open the job assigned to them.
- When a task is finished, export **both** formats with one command. "CVAT for video 1.1" does not contain the scene
  and notable tags, so the images export is needed as well:

```bash
python scripts/gt/export_task.py --url http://<CVAT_HOST>:8080 --credentials my_cvat.txt \
    --task <item id> --out "<Drive folder>/exports"
```

`my_cvat.txt` holds the person's own `CVAT_USERNAME` and `CVAT_PASSWORD`. Without the script, use the task's Actions
menu, "Export task dataset", twice: once with "CVAT for video 1.1" and once with "CVAT for images 1.1".

## 6. Connect over Tailscale (different networks)

1. Install Tailscale from tailscale.com on the host and on each laptop and sign in to the same tailnet (the free plan
   covers up to six users).
2. On the host run `tailscale ip -4` and use that address as `CVAT_HOST`.
3. Start CVAT again with the new address (`docker compose up -d`).
4. Each annotator opens `http://<tailscale address>:8080`.

## 7. Backups and stopping

Stop with `docker compose down` (data stays). Never use `docker compose down -v`, which deletes every task. Export
each finished task to Drive on the day it is finished, which is also the backup.

## Test (task T2)

One annotator on another laptop opens the host address and logs in. Record who and when in the tracker.

## If separate CVAT instances are needed

Fallback from the plan: each laptop runs its own CVAT the same way (`CVAT_HOST` unset, so `http://localhost:8080`),
creates `gt-blind` with the same script from the same label file, and exports every finished task to Drive.
