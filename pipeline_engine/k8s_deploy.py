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


def apply_deployment(namespace: str, app_name: str, image_tag: str):
    """Applies (or rolls forward) a Deployment + Service for this app."""
    ensure_namespace(namespace)

    result = _kubectl(
        ["get", "deployment", app_name, "-n", namespace], check=False
    )
    if result.returncode == 0:
        # Already deployed before — just roll the new image out
        print(f"[K8S] Deployment '{app_name}' exists, updating image to {image_tag}")
        _kubectl([
            "set", "image", f"deployment/{app_name}",
            f"{app_name}={image_tag}", "-n", namespace,
        ])
    else:
        # First deploy for this repo — render the templates and apply
        print(f"[K8S] First deploy for '{app_name}', rendering and applying manifests")
        manifest = _render_manifest(app_name, image_tag, namespace)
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


def _render_manifest(app_name, image_tag, namespace):
    with open(os.path.join(MANIFEST_DIR, "deployment-template.yaml")) as f:
        deploy_yaml = f.read()
    with open(os.path.join(MANIFEST_DIR, "service-template.yaml")) as f:
        svc_yaml = f.read()

    subs = {
        "{{APP_NAME}}": app_name,
        "{{IMAGE_TAG}}": image_tag,
        "{{NAMESPACE}}": namespace,
    }
    for k, v in subs.items():
        deploy_yaml = deploy_yaml.replace(k, v)
        svc_yaml = svc_yaml.replace(k, v)
    return deploy_yaml + "\n---\n" + svc_yaml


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


def rollback_deployment(namespace: str, app_name: str):
    """Rolls back to the previous ReplicaSet — used by the auto-rollback
    feature (Phase 5, and already wired up by the Week 6 anomaly detector)."""
    _kubectl(["rollout", "undo", f"deployment/{app_name}", "-n", namespace])
    _kubectl([
        "rollout", "status", f"deployment/{app_name}",
        "-n", namespace, "--timeout=60s",
    ])
