"""
Kubernetes Deploy Helper — Phase 2 (Week 5)
Wraps the kubectl calls used by the pipeline engine to deploy an image
into a per-repository namespace, and to check rollout health before a
deployment is marked "live".

Requires: Minikube (or k3s) running locally, kubectl on PATH, and the
manifest templates in k8s_manifests/.
"""
import os
import subprocess

MANIFEST_DIR = os.getenv(
    "K8S_MANIFEST_DIR",
    os.path.join(os.path.dirname(__file__), "..", "k8s_manifests"),
)


def _kubectl(args, check=True):
    print(f"[K8S] kubectl {' '.join(args)}")
    result = subprocess.run(["kubectl"] + args, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed: {result.stderr}")
    if result.stdout.strip():
        print(f"[K8S]   → {result.stdout.strip()[:200]}")
    return result


def ensure_namespace(namespace: str):
    """Creates the namespace if it doesn't already exist (idempotent) —
    this is what gives each connected repo its own isolated environment
    (SRS NFR: Security)."""
    print(f"[K8S] Ensuring namespace '{namespace}' exists")
    result = _kubectl(["get", "namespace", namespace], check=False)
    if result.returncode != 0:
        print(f"[K8S] Namespace '{namespace}' does not exist, creating it")
        _kubectl(["create", "namespace", namespace])
        print(f"[K8S] Namespace '{namespace}' created")
    else:
        print(f"[K8S] Namespace '{namespace}' already exists")


def apply_deployment(
    namespace: str, app_name: str, image_tag: str, container_port: int = 8080
):
    """Applies (or rolls forward) a Deployment + Service for this app."""
    ensure_namespace(namespace)
    if not isinstance(container_port, int) or not 1 <= container_port <= 65535:
        raise ValueError(f"Invalid container port: {container_port!r}")
    print(f"[K8S] Applying manifests for '{app_name}' on container port {container_port}")
    manifest = _render_manifest(app_name, image_tag, namespace, container_port)
    result = subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=manifest, capture_output=True, text=True,
    )
    print(f"[K8S] kubectl apply output: {result.stdout.strip()}")
    if result.returncode != 0:
        raise RuntimeError(f"kubectl apply failed: {result.stderr}")

    print(f"[K8S] Waiting for rollout of deployment/{app_name} in {namespace}")
    _kubectl([
        "rollout", "status", f"deployment/{app_name}",
        "-n", namespace, "--timeout=120s",
    ])
    print(f"[K8S] Rollout complete for deployment/{app_name}")


def _render_manifest(app_name, image_tag, namespace, container_port: int = 8080):
    with open(os.path.join(MANIFEST_DIR, "deployment-template.yaml")) as f:
        deploy_yaml = f.read()
    with open(os.path.join(MANIFEST_DIR, "service-template.yaml")) as f:
        svc_yaml = f.read()

    subs = {
        "{{APP_NAME}}": app_name,
        "{{IMAGE_TAG}}": image_tag,
        "{{NAMESPACE}}": namespace,
        "{{CONTAINER_PORT}}": str(container_port),
    }
    for k, v in subs.items():
        deploy_yaml = deploy_yaml.replace(k, v)
        svc_yaml = svc_yaml.replace(k, v)
    return deploy_yaml + "\n---\n" + svc_yaml


def get_access_url(namespace: str, app_name: str) -> str | None:
    """Build a browser URL from the service's NodePort and Minikube IP."""
    try:
        service = subprocess.run(
            ["kubectl", "get", "service", app_name, "-n", namespace,
             "-o", "jsonpath={.spec.ports[0].nodePort}"],
            capture_output=True, text=True, timeout=15,
        )
        node_port = service.stdout.strip()
        if service.returncode == 0 and node_port.isdigit():
            minikube_ip = subprocess.run(
                ["minikube", "ip"], capture_output=True, text=True, timeout=15
            )
            address = minikube_ip.stdout.strip()
            if minikube_ip.returncode == 0 and address:
                return f"http://{address}:{node_port}"
    except (OSError, subprocess.TimeoutExpired):
        pass

    # `minikube service --url` also works with a NodePort service and handles
    # Minikube drivers that expose a host-side tunnel instead of a routable IP.
    try:
        result = subprocess.run(
            ["minikube", "service", app_name, "-n", namespace, "--url"],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().splitlines()[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def check_rollout_health(namespace: str, app_name: str) -> bool:
    """Confirms pods are Running + Ready — called before a deployment is
    marked 'live' in the DB (SRS FR11 groundwork)."""
    print(f"[K8S] Checking rollout health for {app_name} in {namespace}")
    try:
        result = _kubectl([
            "get", "pods", "-n", namespace, "-l", f"app={app_name}",
            "-o",
            "jsonpath={range .items[*]}{.status.phase}{','}"
            "{range .status.conditions[?(@.type==\"Ready\")]}{.status}{end}{\"\\n\"}{end}",
        ])
        out = result.stdout.strip()
        lines = [l for l in out.splitlines() if l.strip()]
        if not lines:
            print(f"[K8S] No pods found for {app_name}")
            return False
        healthy = all(line.startswith("Running,True") for line in lines)
        print(f"[K8S] Pod status lines: {lines} → healthy={healthy}")
        return healthy
    except RuntimeError as e:
        print(f"[K8S] Health check failed: {e}")
        return False


def check_image_available(image_tag: str, env: dict | None = None) -> bool:
    """Checks whether the given Docker image tag exists locally in Docker."""
    if not image_tag or ":" not in image_tag:
        return False
    try:
        cmd = ["docker", "images", "-q", image_tag]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=10)
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception as e:
        print(f"[K8S] Image availability check failed ({e})")
        return False


def rollback_to_image(namespace: str, app_name: str, image_tag: str):
    """Restore a specific recorded image version into Kubernetes.
    Validates namespace, deployment existence, applies image, waits for rollout,
    and confirms pod health before succeeding."""
    import re
    app_name = re.sub(r"[^a-z0-9-]", "-", app_name.lower()).strip("-")[:63]

    if not image_tag or ":" not in image_tag:
        raise ValueError(f"Invalid image tag: {image_tag!r}")
    if image_tag.strip().endswith(":latest"):
        raise ValueError(f"Image tag cannot be 'latest': {image_tag!r}")

    # Verify namespace exists
    ns_check = _kubectl(["get", "namespace", namespace], check=False)
    if ns_check.returncode != 0:
        raise RuntimeError(f"Kubernetes namespace '{namespace}' does not exist")

    # Verify deployment exists
    dep_check = _kubectl(["get", "deployment", app_name, "-n", namespace], check=False)
    if dep_check.returncode != 0:
        raise RuntimeError(
            f"Kubernetes deployment '{app_name}' does not exist in namespace '{namespace}'"
        )

    print(f"[K8S] Setting image on deployment/{app_name} to {image_tag}")
    _kubectl([
        "set", "image",
        f"deployment/{app_name}",
        f"{app_name}={image_tag}",
        "-n", namespace,
    ])

    print(f"[K8S] Waiting for rollout of deployment/{app_name} to finish")
    _kubectl([
        "rollout", "status",
        f"deployment/{app_name}",
        "-n", namespace,
        "--timeout=60s",
    ])

    # Confirm health before reporting success
    healthy = check_rollout_health(namespace, app_name)
    if not healthy:
        raise RuntimeError(
            f"Rollout of image '{image_tag}' for {app_name} in {namespace} failed health checks"
        )
    print(f"[K8S] Rollback to image {image_tag} succeeded and is healthy")
    return True


def rollback_deployment(namespace: str, app_name: str):
    """Rolls back the deployment to the previous version.
    Maintains compatibility with Week 6 anomaly detector.
    Attempts to identify the previous live/known-good deployment from SQLite;
    if found, rolls back to that exact image. Otherwise, falls back to kubectl rollout undo."""
    import re
    app_name = re.sub(r"[^a-z0-9-]", "-", app_name.lower()).strip("-")[:63]

    prev_image = None
    try:
        import sqlite3
        db_path = os.getenv("DB_PATH", "db/platform.db")
        if os.path.exists(db_path):
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            row = cur.execute(
                """SELECT d.image_tag FROM deployments d
                   JOIN pipeline_runs pr ON d.pipeline_run_id = pr.id
                   JOIN repositories r ON pr.repository_id = r.id
                   WHERE (r.k8s_namespace = ? OR r.name = ?)
                     AND d.status IN ('live', 'rolled_back')
                     AND d.image_tag IS NOT NULL
                   ORDER BY d.id DESC LIMIT 1 OFFSET 1""",
                (namespace, app_name),
            ).fetchone()
            if row and row["image_tag"]:
                prev_image = row["image_tag"]
            conn.close()
    except Exception as e:
        print(f"[K8S] Notice: Could not lookup previous image from DB ({e})")

    if prev_image:
        print(f"[K8S] Rolling back {app_name} to previous recorded image: {prev_image}")
        rollback_to_image(namespace, app_name, prev_image)
    else:
        print(f"[K8S] Rolling back {app_name} via kubectl rollout undo")
        _kubectl(["rollout", "undo", f"deployment/{app_name}", "-n", namespace])
        _kubectl([
            "rollout", "status", f"deployment/{app_name}",
            "-n", namespace, "--timeout=60s",
        ])
        if not check_rollout_health(namespace, app_name):
            raise RuntimeError(f"Rollout undo for {app_name} failed health checks")
