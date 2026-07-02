"""Pydantic request/response schemas for the intrusion-detection API."""
from typing import Literal

from pydantic import BaseModel, Field

ProtocolType = Literal["icmp", "tcp", "udp"]

Service = Literal[
    "IRC", "X11", "Z39_50", "aol", "auth", "bgp", "courier", "csnet_ns", "ctf",
    "daytime", "discard", "domain", "domain_u", "echo", "eco_i", "ecr_i", "efs",
    "exec", "finger", "ftp", "ftp_data", "gopher", "harvest", "hostnames",
    "http", "http_2784", "http_443", "http_8001", "imap4", "iso_tsap", "klogin",
    "kshell", "ldap", "link", "login", "mtp", "name", "netbios_dgm",
    "netbios_ns", "netbios_ssn", "netstat", "nnsp", "nntp", "ntp_u", "other",
    "pm_dump", "pop_2", "pop_3", "printer", "private", "red_i", "remote_job",
    "rje", "shell", "smtp", "sql_net", "ssh", "sunrpc", "supdup", "systat",
    "telnet", "tftp_u", "tim_i", "time", "urh_i", "urp_i", "uucp", "uucp_path",
    "vmnet", "whois",
]

Flag = Literal[
    "OTH", "REJ", "RSTO", "RSTOS0", "RSTR", "S0", "S1", "S2", "S3", "SF", "SH"
]


class NetworkConnection(BaseModel):
    """A single network connection record in NSL-KDD's 41-feature format."""

    duration: float = Field(0, ge=0, description="Length of the connection, in seconds")
    protocol_type: ProtocolType
    service: Service
    flag: Flag
    src_bytes: float = Field(0, ge=0)
    dst_bytes: float = Field(0, ge=0)
    land: int = Field(0, ge=0, le=1)
    wrong_fragment: float = Field(0, ge=0)
    urgent: float = Field(0, ge=0)
    hot: float = Field(0, ge=0)
    num_failed_logins: float = Field(0, ge=0)
    logged_in: int = Field(0, ge=0, le=1)
    num_compromised: float = Field(0, ge=0)
    root_shell: int = Field(0, ge=0, le=1)
    su_attempted: float = Field(0, ge=0)
    num_root: float = Field(0, ge=0)
    num_file_creations: float = Field(0, ge=0)
    num_shells: float = Field(0, ge=0)
    num_access_files: float = Field(0, ge=0)
    num_outbound_cmds: float = Field(0, ge=0)
    is_host_login: int = Field(0, ge=0, le=1)
    is_guest_login: int = Field(0, ge=0, le=1)
    count: float = Field(0, ge=0)
    srv_count: float = Field(0, ge=0)
    serror_rate: float = Field(0, ge=0, le=1)
    srv_serror_rate: float = Field(0, ge=0, le=1)
    rerror_rate: float = Field(0, ge=0, le=1)
    srv_rerror_rate: float = Field(0, ge=0, le=1)
    same_srv_rate: float = Field(0, ge=0, le=1)
    diff_srv_rate: float = Field(0, ge=0, le=1)
    srv_diff_host_rate: float = Field(0, ge=0, le=1)
    dst_host_count: float = Field(0, ge=0)
    dst_host_srv_count: float = Field(0, ge=0)
    dst_host_same_srv_rate: float = Field(0, ge=0, le=1)
    dst_host_diff_srv_rate: float = Field(0, ge=0, le=1)
    dst_host_same_src_port_rate: float = Field(0, ge=0, le=1)
    dst_host_srv_diff_host_rate: float = Field(0, ge=0, le=1)
    dst_host_serror_rate: float = Field(0, ge=0, le=1)
    dst_host_srv_serror_rate: float = Field(0, ge=0, le=1)
    dst_host_rerror_rate: float = Field(0, ge=0, le=1)
    dst_host_srv_rerror_rate: float = Field(0, ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
                "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
                "src_bytes": 232, "dst_bytes": 8153, "land": 0, "wrong_fragment": 0,
                "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
                "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
                "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
                "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
                "count": 5, "srv_count": 5, "serror_rate": 0.2, "srv_serror_rate": 0.2,
                "rerror_rate": 0, "srv_rerror_rate": 0, "same_srv_rate": 1.0,
                "diff_srv_rate": 0, "srv_diff_host_rate": 0, "dst_host_count": 30,
                "dst_host_srv_count": 255, "dst_host_same_srv_rate": 1.0,
                "dst_host_diff_srv_rate": 0, "dst_host_same_src_port_rate": 0.03,
                "dst_host_srv_diff_host_rate": 0.04, "dst_host_serror_rate": 0.03,
                "dst_host_srv_serror_rate": 0.01, "dst_host_rerror_rate": 0,
                "dst_host_srv_rerror_rate": 0.01,
            }
        }
    }


class PredictionResponse(BaseModel):
    prediction: Literal["normal", "attack"]
    attack_probability: float = Field(..., ge=0, le=1)
    model_version: str


class BatchPredictionRequest(BaseModel):
    connections: list[NetworkConnection]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
