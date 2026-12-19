import json
import ssl
from ipaddress import ip_address
from os import getenv
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlencode
from urllib.request import HTTPSHandler, HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import BaseModel, Field, TypeAdapter

from app.backend.admin.operations import monitoring_url
from app.backend.auth.accounts import AuthDatabase
from app.backend.errors import ApiError

SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


class ContainerImage(BaseModel):
    name: str
    image: str


class PodPlacement(BaseModel):
    name: str
    node: str | None
    availabilityZone: str | None
    phase: str | None
    containers: list[ContainerImage]


class ServicePlacement(BaseModel):
    name: str
    pods: list[PodPlacement]


class SystemStatus(BaseModel):
    deploymentVersion: str | None
    configVersion: int | None
    clusterStatus: Literal["available", "unconfigured"]
    services: list[ServicePlacement]
    links: dict[str, str]


class _Metadata(BaseModel):
    name: str
    labels: dict[str, str] = Field(default_factory=dict)


class _PodSpec(BaseModel):
    nodeName: str | None = None
    containers: list[ContainerImage]


class _PodState(BaseModel):
    phase: str | None = None


class _Pod(BaseModel):
    metadata: _Metadata
    spec: _PodSpec
    status: _PodState = Field(default_factory=_PodState)


class _Node(BaseModel):
    metadata: _Metadata


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_cluster(selector: str) -> list[ServicePlacement]:
    host = ip_address(getenv("KUBERNETES_SERVICE_HOST", ""))
    address = f"[{host}]" if host.version == 6 else str(host)
    port = int(getenv("KUBERNETES_SERVICE_PORT_HTTPS", "443"))
    if not 1 <= port <= 65535:
        raise ValueError("invalid Kubernetes port")
    base_url = f"https://{address}:{port}"
    namespace = (SERVICE_ACCOUNT / "namespace").read_text(encoding="utf-8").strip()
    token = (SERVICE_ACCOUNT / "token").read_text(encoding="utf-8").strip()
    if not namespace or not token:
        raise ValueError("incomplete service account credentials")
    tls = ssl.create_default_context(cafile=str(SERVICE_ACCOUNT / "ca.crt"))
    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=tls), _NoRedirect())

    def list_items(resource: str, query: str = "") -> list:
        url = f"{base_url}{resource}{query}"
        request = Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        with opener.open(request, timeout=4) as response:
            payload = response.read(8_000_001)
        if len(payload) > 8_000_000:
            raise ValueError("Kubernetes response exceeds size limit")
        return json.loads(payload)["items"]

    pods = TypeAdapter(list[_Pod]).validate_python(list_items(
        f"/api/v1/namespaces/{quote(namespace, safe='')}/pods",
        "?" + urlencode({"labelSelector": selector}),
    ))
    nodes = TypeAdapter(list[_Node]).validate_python(list_items("/api/v1/nodes")) if pods else []
    zones = {node.metadata.name: node.metadata.labels.get("topology.kubernetes.io/zone") for node in nodes}
    services: dict[str, list[PodPlacement]] = {}
    for pod in sorted(pods, key=lambda item: item.metadata.name):
        labels = pod.metadata.labels
        service = labels.get("app.kubernetes.io/name") or labels.get("app") or pod.metadata.name
        services.setdefault(service, []).append(PodPlacement(
            name=pod.metadata.name, node=pod.spec.nodeName, availabilityZone=zones.get(pod.spec.nodeName),
            phase=pod.status.phase, containers=pod.spec.containers,
        ))
    return [ServicePlacement(name=name, pods=pods) for name, pods in sorted(services.items())]


def read_system_status(db: AuthDatabase) -> SystemStatus:
    selector = getenv("LMS_KUBERNETES_POD_SELECTOR", "").strip()
    try:
        services = _read_cluster(selector) if selector else []
    except (OSError, ValueError, KeyError, TypeError):
        raise ApiError(503, "CLUSTER_STATUS_UNAVAILABLE", "쿠버네티스 상태를 읽을 수 없습니다.") from None
    version = db.execute("SELECT max(config_version) AS version FROM model_configs").fetchone()["version"]
    grafana = monitoring_url(getenv("LMS_GRAFANA_URL"))
    return SystemStatus(
        deploymentVersion=getenv("LMS_DEPLOYMENT_VERSION"), configVersion=version,
        clusterStatus="available" if selector else "unconfigured", services=services,
        links={"grafana": grafana} if grafana is not None else {},
    )
