import json
import ssl
from ipaddress import ip_address
from os import getenv
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import HTTPSHandler, HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import AwareDatetime, BaseModel, Field, TypeAdapter, computed_field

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

    @computed_field
    @property
    def az(self) -> str | None:
        return self.availabilityZone

    @computed_field
    @property
    def status(self) -> str | None:
        return self.phase


class ReplicaCounts(BaseModel):
    ready: int
    desired: int | None = None


class ServicePlacement(BaseModel):
    name: str
    replicas: ReplicaCounts
    pods: list[PodPlacement]


class MonitoringLink(BaseModel):
    label: str
    url: str


class SystemStatus(BaseModel):
    deploymentVersion: str | None
    imageTag: str | None
    gitCommit: str | None
    deployedAt: AwareDatetime | None
    configVersion: int | None
    clusterStatus: Literal["available", "unconfigured"]
    services: list[ServicePlacement]
    links: list[MonitoringLink]

    @computed_field
    @property
    def version(self) -> str | None:
        return self.deploymentVersion


class _Metadata(BaseModel):
    name: str
    labels: dict[str, str] = Field(default_factory=dict)

    @property
    def service_name(self) -> str:
        return self.labels.get("app.kubernetes.io/name") or self.labels.get("app") or self.name


class _PodSpec(BaseModel):
    nodeName: str | None = None
    containers: list[ContainerImage]


class _PodCondition(BaseModel):
    type: str
    status: str


class _PodState(BaseModel):
    phase: str | None = None
    conditions: list[_PodCondition] = Field(default_factory=list)


class _Pod(BaseModel):
    metadata: _Metadata
    spec: _PodSpec
    status: _PodState = Field(default_factory=_PodState)


class _Node(BaseModel):
    metadata: _Metadata


class _DeploymentSpec(BaseModel):
    replicas: int = 1


class _DeploymentStatus(BaseModel):
    readyReplicas: int = 0


class _Deployment(BaseModel):
    metadata: _Metadata
    spec: _DeploymentSpec
    status: _DeploymentStatus = Field(default_factory=_DeploymentStatus)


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

    namespace_path = quote(namespace, safe="")
    query = "?" + urlencode({"labelSelector": selector})
    pods = TypeAdapter(list[_Pod]).validate_python(list_items(f"/api/v1/namespaces/{namespace_path}/pods", query))
    nodes = TypeAdapter(list[_Node]).validate_python(list_items("/api/v1/nodes")) if pods else []
    try:
        deployments = TypeAdapter(list[_Deployment]).validate_python(list_items(
            f"/apis/apps/v1/namespaces/{namespace_path}/deployments", query,
        ))
    except HTTPError as exc:
        if exc.code != 403:
            raise
        deployments = []

    zones = {node.metadata.name: node.metadata.labels.get("topology.kubernetes.io/zone") for node in nodes}
    services: dict[str, list[PodPlacement]] = {}
    ready_pods: dict[str, int] = {}
    for pod in sorted(pods, key=lambda item: item.metadata.name):
        service = pod.metadata.service_name
        services.setdefault(service, []).append(PodPlacement(
            name=pod.metadata.name, node=pod.spec.nodeName, availabilityZone=zones.get(pod.spec.nodeName),
            phase=pod.status.phase, containers=pod.spec.containers,
        ))
        ready_pods[service] = ready_pods.get(service, 0) + any(
            condition.type == "Ready" and condition.status == "True" for condition in pod.status.conditions
        )

    replicas: dict[str, ReplicaCounts] = {}
    for deployment in deployments:
        name = deployment.metadata.service_name
        counts = replicas.setdefault(name, ReplicaCounts(ready=0, desired=0))
        counts.ready += deployment.status.readyReplicas
        counts.desired = (counts.desired or 0) + deployment.spec.replicas
    return [
        ServicePlacement(
            name=name, pods=services.get(name, []),
            replicas=replicas.get(name) or ReplicaCounts(ready=ready_pods[name]),
        )
        for name in sorted(services.keys() | replicas.keys())
    ]


def read_system_status(db: AuthDatabase) -> SystemStatus:
    selector = getenv("LMS_KUBERNETES_POD_SELECTOR", "").strip()
    try:
        services = _read_cluster(selector) if selector else []
        deployed_at = TypeAdapter(AwareDatetime | None).validate_python(getenv("LMS_DEPLOYED_AT") or None)
    except (OSError, ValueError, KeyError, TypeError):
        raise ApiError(503, "CLUSTER_STATUS_UNAVAILABLE", "쿠버네티스 상태를 읽을 수 없습니다.") from None
    version = db.execute("SELECT max(config_version) AS version FROM model_configs").fetchone()["version"]
    grafana = monitoring_url(getenv("LMS_GRAFANA_URL"))
    return SystemStatus(
        deploymentVersion=getenv("LMS_DEPLOYMENT_VERSION") or None, configVersion=version,
        imageTag=getenv("LMS_IMAGE_TAG") or None, gitCommit=getenv("LMS_GIT_COMMIT") or None,
        deployedAt=deployed_at,
        clusterStatus="available" if selector else "unconfigured", services=services,
        links=[MonitoringLink(label="Grafana", url=grafana)] if grafana is not None else [],
    )
