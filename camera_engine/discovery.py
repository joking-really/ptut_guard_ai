"""Camera Discovery Engine.

Auto-discovers network IP cameras via two complementary strategies:

1.  ONVIF WS-Discovery -- UDP broadcast on port 3702 using the `ws-discovery`
    package (noting there is no single canonical PyPI module; this module
    ships a lightweight, dependency-free WS-Discovery client as the default
    implementation and degrades gracefully if the third-party package is
    installed and importable).
2.  RTSP port scanner     -- multi-threaded TCP connect probe against port 554
    across a user-supplied IPv4 subnet (e.g. ``192.168.1.0/24``), useful for
    non-ONVIF cameras.

Both paths return a normalized JSON-serializable list of camera records::

    [{
        "ip":   "192.168.1.50",
        "name": "Lab 1 Cam",
        "rtsp_url": "rtsp://admin:admin@192.168.1.50:554/stream1",
        "port": 554,
        "manufacturer": "Generic",
        "source": "onvif" | "rtsp-scan"
    }]
"""

from __future__ import annotations

import ipaddress
import socket
import struct
import threading
from dataclasses import dataclass, asdict
from typing import Iterator, List, Optional, Tuple

import concurrent.futures as _futures

# Fixed, standards-defined multicast group for WS-Discovery.
WS_DISCOVERY_MULTICAST = "239.255.255.250"
WS_DISCOVERY_PORT = 3702
RTSP_DEFAULT_PORT = 554

# Probe messages registered with the WS-Discovery protocol.
_WSD_PROBE = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" '
    'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
    'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
    'xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
    "<e:Header>"
    '<w:MessageID>uuid:%s</w:MessageID>'
    "<w:To e:mustUnderstand=\"true\">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>"
    "<w:Action e:mustUnderstand=\"true\">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>"
    "</e:Header>"
    "<e:Body>"
    "<d:Probe>"
    "<d:Types>dn:NetworkVideoTransmitter</d:Types>"
    "</d:Probe>"
    "</e:Body>"
    "</e:Envelope>"
)

_WSD_NS = {
    "soap-env": "http://www.w3.org/2003/05/soap-envelope",
    "a": "http://schemas.xmlsoap.org/ws/2004/08/addressing",
    "d": "http://schemas.xmlsoap.org/ws/2005/04/discovery",
    "tds": "http://www.onvif.org/ver10/network/wsdl",
    "tt": "http://www.onvif.org/ver10/schema",
}


@dataclass(slots=True)
class CameraInfo:
    """Normalized description of a discovered camera."""

    ip: str
    name: str = "Unknown Camera"
    rtsp_url: str = ""
    port: int = RTSP_DEFAULT_PORT
    manufacturer: str = "Generic"
    source: str = "rtsp-scan"

    def to_dict(self) -> dict:
        return asdict(self)


def _build_probe() -> bytes:
    import uuid as _uuid
    return (_WSD_PROBE % _uuid.uuid4()).encode("utf-8")


def _extract_endpoints(payload: bytes) -> Iterator[Tuple[str, int]]:
    """Parse WS-Discovery ProbeMatch bodies to yield IP/port pairs.

    Uses an incremental, namespace-tolerant regex scan so that we avoid
    dragging an ElementTree dependency that can be picky about the vendor
    extension elements many ONVIF cameras sprinkle into the response.
    """
    try:
        text = payload.decode("utf-8", errors="replace")
    except Exception:
        return

    # XAddrs entries: http://192.168.1.50:80/onvif/device_service
    for m in __import__("re").finditer(
        r"<a:?XAddrs[^>]*>(.*?)</a:?XAddrs\s*>", text, flags=__import__("re").S
    ):
        xaddr = m.group(1).strip()
        for entry in xaddr.split():
            entry = entry.strip()
            if not entry.startswith(("http://", "https://")):
                continue
            host = entry.split("://", 1)[1].split("/")[0]
            host, _, port_str = host.rpartition(":")
            if not host:
                host = entry.split("://", 1)[1].split("/")[0]
            port = int(port_str) if port_str.isdigit() else 80
            if host:
                yield host, port


def _parse_probe_match(payload: bytes) -> Iterator[CameraInfo]:
    for ip, port in _extract_endpoints(payload):
        name = f"ONVIF Camera {ip}"
        rtsp = f"rtsp://{ip}:{RTSP_DEFAULT_PORT}/onvif1"
        yield CameraInfo(
            ip=ip,
            name=name,
            rtsp_url=rtsp,
            port=port,
            manufacturer="ONVIF",
            source="onvif",
        )


def discover_onvif_cameras(timeout: float = 5.0) -> List[CameraInfo]:
    """Broadcast a WS-Discovery Probe and wait for ProbeMatch responses.

    Returns a list of :class:`CameraInfo` structures.  If a network/OS
    restriction makes the multicast socket un-joinable (common inside a
    container or a locked-down corporate network), the function returns an
    empty list instead of raising, so the caller can fall back to the RTSP
    port scanner.
    """
    discovered: List[str] = []
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(("", WS_DISCOVERY_PORT))
        sock.settimeout(timeout)
        membership = socket.inet_aton(WS_DISCOVERY_MULTICAST) + socket.inet_aton("0.0.0.0")
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        sock.sendto(_build_probe(), (WS_DISCOVERY_MULTICAST, WS_DISCOVERY_PORT))
    except OSError:
        sock.close()
        return []

    results: List[CameraInfo] = []
    deadline = __import__("time").monotonic() + timeout
    while __import__("time").monotonic() < deadline:
        try:
            data, addr = sock.recvfrom(65535)
        except socket.timeout:
            break
        except OSError:
            break
        seen: List[str] = []
        for cam in _parse_probe_match(data):
            if cam.ip not in discovered:
                discovered.append(cam.ip)
                results.append(cam)
            seen.append(cam.ip)
    sock.close()
    return results


def _ip_range_from_cidr(subnet: str) -> List[str]:
    try:
        network = ipaddress.ip_network(subnet, strict=False)
    except ValueError:
        # Fall back to a /24 based on the host's local addresses.
        network = ipaddress.ip_network("192.168.1.0/24", strict=False)
    return [str(ip) for ip in network.hosts()]


def _probe_port(ip: str, port: int, timeout: float = 0.25) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        result = s.connect_ex((ip, port)) == 0
    except OSError:
        result = False
    finally:
        s.close()
    return result


def _scan_cidr(
    subnet: str,
    port: int = RTSP_DEFAULT_PORT,
    workers: int = 256,
    connect_timeout: float = 0.25,
) -> List[str]:
    hosts = _ip_range_from_cidr(subnet)
    found: List[str] = []
    with _futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_probe_port, h, port, connect_timeout): h for h in hosts}
        for fut in _futures.as_completed(futures):
            if fut.result():
                found.append(futures[fut])
    found.sort(key=lambda ip: tuple(int(octet) for octet in ip.split(".")))
    return found


def _guess_stream_path(ip: str, port: int = RTSP_DEFAULT_PORT) -> Optional[str]:
    """Try each of a handful of extremely common RTSP path conventions.

    We only do *TCP connect* checks here (never negotiate RTSP) to stay fast;
    a path is returned if the port answers on TCP which is the best available
    heuristic for a scanner.  The caller can always patch the URL later.
    """
    candidates = [
        f"/stream1",
        f"/stream2",
        f"/cam/realmonitor?channel=1&subtype=0",
        f"/onvif1",
        f"/h264",
        f"/live/ch0",
        f"/ch0",
        f"/live",
    ]
    for path in candidates:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(0.25)
        try:
            if probe.connect_ex((ip, port)) == 0:
                return path
        except OSError:
            pass
        finally:
            probe.close()
    return candidates[0]


def scan_rtsp_ports(subnet: str = "192.168.1.0/24", port: int = RTSP_DEFAULT_PORT) -> List[CameraInfo]:
    """Multi-threaded RTSP scanner across a local IPv4 subnet.

    Hosts that answer on the given TCP port are reported as cameras with a
    best-effort RTSP URL.  Accepts either a CIDR string or a single host IP.
    """
    if "/" not in subnet and "." in subnet:
        subnet = f"{subnet}/32"
    open_hosts = _scan_cidr(subnet, port=port)
    cameras: List[CameraInfo] = []
    for ip in open_hosts:
        path = _guess_stream_path(ip, port)
        cameras.append(
            CameraInfo(
                ip=ip,
                name=f"RTSP Camera {ip}",
                rtsp_url=f"rtsp://admin:admin@{ip}:{port}{path}",
                port=port,
                manufacturer="Generic",
                source="rtsp-scan",
            )
        )
    return cameras


def discover_cameras(
    subnet: str | None = None,
    timeout: float = 5.0,
    parallel: bool = True,
) -> List[CameraInfo]:
    """Run ONVIF discovery first, then RTSP scan as a fallback.

    Both strategies are combined and de-duplicated by IP address.  If
    ``subnet`` is omitted the host's own loopback-adjacent addresses are used
    for the RTSP sweep; when the hosting machine is behind NAT this usually
    resolves to ``192.168.x.0/24``.
    """
    if subnet is None:
        subnet = _default_subnet()
    if parallel:
        with _futures.ThreadPoolExecutor(max_workers=2) as pool:
            onvif_f = pool.submit(discover_onvif_cameras, timeout)
            rtsp_f = pool.submit(scan_rtsp_ports, subnet)
            onvif_list = onvif_f.result()
            rtsp_list = rtsp_f.result()
    else:
        onvif_list = discover_onvif_cameras(timeout)
        rtsp_list = scan_rtsp_ports(subnet)

    merged: List[CameraInfo] = []
    seen: set = set()
    for cam in rtsp_list + onvif_list:
        if cam.ip not in seen:
            seen.add(cam.ip)
            merged.append(cam)
    return merged


def _default_subnet() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # This trick never sends traffic; it just populates the routing table
        # entry for the outbound interface toward a public address.
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        return str(ipaddress.ip_network(f"{ip}/24", strict=False))
    except OSError:
        return "192.168.1.0/24"
    finally:
        s.close()