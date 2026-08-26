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
    result = subprocess.run(["kubectl"] + args, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)} failed: {result.stderr}")
    return result.stdout.strip()


def ensure_namespace(namespace: str):
    """Creates the namespace if it doesn't already exist (idempotent) —
    this is what gives each connected repo its own isolated environment
    (SRS NFR: Security)."""
    existing = _kubectl(["get", "namespace", namespace], check=False)
    if not existing:
        _kubectl(["create", "namespace", namespace])


def apply_deployment(namespace: str, app_name: str, image_tag: str):
    """Applies (or rolls forward) a Deployment + Service for this app."""
    ensure_namespace(namespace)

    deploy_exists = _kubectl(
        ["get", "deployment", app_name, "-n", namespace], check=False
    )
    if deploy_exists:
        # Already deployed before — just roll the new image out
        _kubectl([
            "set", "image", f"deployment/{app_name}",
            f"{app_name}={image_tag}", "-n", namespace,
        ])
    else:
        # First deploy for this repo — render the templates and apply
        manifest = _render_manifest(app_name, image_tag, namespace)
        result = subprocess.run(
            ["kubectl", "apply", "-f", "-"],
            input=manifest, capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"kubectl apply failed: {result.stderr}")

    _kubectl([
        "rollout", "status", f"deployment/{app_name}",
        "-n", namespace, "--timeout=60s",
    ])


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
    try:
        out = _kubectl([
            "get", "pods", "-n", namespace, "-l", f"app={app_name}",
            "-o",
            "jsonpath={range .items[*]}{.status.phase}{','}"
            "{range .status.conditions[?(@.type==\"Ready\")]}{.status}{end}{\"\\n\"}{end}",
        ])
        lines = [l for l in out.splitlines() if l.strip()]
        if not lines:
            return False
        return all(line.startswith("Running,True") for line in lines)
    except RuntimeError:
        return False


def rollback_deployment(namespace: str, app_name: str):
    """Rolls back to the previous ReplicaSet — used by the auto-rollback
    feature (Phase 5, and already wired up by the Week 6 anomaly detector)."""
    _kubectl(["rollout", "undo", f"deployment/{app_name}", "-n", namespace])
    _kubectl([
        "rollout", "status", f"deployment/{app_name}",
        "-n", namespace, "--timeout=60s",
    ])
