use core::any::TypeId;
use core::mem;
use core::net::SocketAddr;
use std::borrow::Cow;
use std::sync::Arc;

use ironrdp_core::{Encode, WriteBuf, decode, encode_vec};
use ironrdp_pdu::rdp::capability_sets::WindowSupportLevel;
use ironrdp_pdu::rdp::security_exchange::SecurityExchangePdu;
use ironrdp_pdu::rdp::server_license::ServerCertificate;
use ironrdp_pdu::rdp::session_info::ServerAutoReconnect;
use ironrdp_pdu::x224::X224;
use ironrdp_pdu::{PduHint, gcc, mcs, nego, rdp};
use ironrdp_svc::{MAX_STATIC_CHANNELS, StaticChannelKey, StaticChannelSet, StaticVirtualChannel, SvcClientProcessor};
use rand::RngCore as _;
use tracing::{debug, error, info, warn};

use crate::channel_connection::{ChannelConnectionSequence, ChannelConnectionState};
use crate::connection_activation::{
    ConnectionActivationFactory, ConnectionActivationSequence, ConnectionActivationState,
};
use crate::legacy_security::{LegacySecurityCodec, SessionKeys, encrypt_client_random};
use crate::license_exchange::{LicenseExchangeSequence, NoopLicenseCache};
use crate::{
    Config, ConnectorError, ConnectorErrorExt as _, ConnectorErrorKind, ConnectorResult, DesktopSize, MonotonicInstant,
    NegotiationFailure, Sequence, State, Written, encode_x224_packet, general_err, reason_err,
};

/// Maximum number of `Initiate Multitransport Request` PDUs the server is
/// permitted to send during bootstrapping, per MS-RDPBCGR 2.2.15.1 (one per
/// transport protocol: reliable + lossy UDP).
const MAX_MULTITRANSPORT_REQUESTS: usize = 2;

/// Skips past this count in `MultitransportBootstrapping` without a matching
/// multitransport request, [`log_skipped_non_multitransport_pdu`] escalates from
/// `debug!` to `warn!`. The phase has no deadline of its own — it ends on the
/// Demand Active, which only the server can send — so this trail is what makes a
/// server stuck probing visible in a release run instead of silent.
const MULTITRANSPORT_SKIP_WARN_THRESHOLD: u32 = 3;

/// Size of the auto-detect header that precedes a Bandwidth Measure payload.
///
/// `headerLength` + `headerTypeId` + `sequenceNumber` + `requestType` +
/// `payloadLength`, which [MS-RDPBCGR] 2.2.14.1.3 pins by requiring
/// `headerLength` to be 0x08.
const AUTO_DETECT_HEADER_LEN: u32 = 8;

/// What one Bandwidth Measure message contributes to the Network Characteristics
/// Byte Count store, and the canonical source for the connect-time bandwidth
/// reasoning this file uses in several places (`UNMEASURABLE_INTERVAL_MS`, the
/// `BandwidthMeasureStop` arm below, [`Sequence::step`]'s doc). Those restate
/// only their own local decision plus a pointer here, so the reasoning behind
/// each one stays single-sourced instead of drifting across independent copies.
///
/// **What is counted.** [MS-RDPBCGR] 3.2.5.14 gives connect-time detection
/// exactly two accumulation steps, one on the Bandwidth Measure Payload and one
/// on the 0x002B Stop, both reading "increment ... by the value specified in
/// the **payloadLength** field plus the size of the header fields (8 bytes)".
/// The section's other accumulation rule, the one that counts every byte
/// received while the window is open, belongs to the 0x0014 and 0x0114 Starts,
/// the reliable and lossy UDP variants. Connect-time is 0x1014, whose step list
/// contains no such clause, so on this path the two per-message increments are
/// the whole of the byte count.
///
/// **Which request types are in scope.** Only the 0x002B Stop, encapsulated in
/// an Auto-Detect Request PDU during the connect-time phase, is handled here.
/// [MS-RDPBCGR] 2.2.14.1.4 scopes the Auto-Detect-Request-PDU form of 0x0429 to
/// *after* the RDP Connection Sequence has completed, so it cannot legitimately
/// arrive here; its other form, and 0x0629, are tunneled over a multitransport
/// channel this step never sees. The same 2.2.14.1.4 split sets `headerLength`
/// to 0x08 for 0x002B and 0x06 otherwise, which is what fixes `AUTO_DETECT_HEADER_LEN`
/// at 8 for this path specifically.
///
/// **Windows that could not be timed.** A driver whose `received_at` is always
/// `None` never opens a window (see [`Sequence::step`]'s doc), so its Results
/// report only the Stop's own payload against the untimed floor
/// (`UNMEASURABLE_INTERVAL_MS`) rather than a full count divided by a
/// `timeDelta` nobody measured. [MS-RDPBCGR] 3.2.5.14 states the Payload
/// increment unconditionally; gating it on the window being open is a
/// deliberate SHOULD-level deviation. It under-reports rather than over-reports
/// (a server acting on 3.3.5.14 picks conservative settings for such a client),
/// so it is not treated as a spec violation worth rejecting.
///
/// **This deliberately does not match FreeRDP.** FreeRDP counts the whole PDU
/// length at the framing layer, `bandwidthMeasureByteCount += length` in
/// `libfreerdp/core/rdp.c` after `rdp_read_header`, for any window including
/// connect-time, and then adds `payloadLength` again in
/// `libfreerdp/core/autodetect.c` for the Payload and the Stop. On the
/// connect-time path that counts the payload twice and adds framing bytes the
/// spec does not ask for. The figure is an informational QoS hint and the server
/// proceeds either way, so following the spec costs no interop and is easier to
/// justify than reproducing the reference's arithmetic. (This citation names
/// files and expressions in a project outside this tree; it may drift as
/// FreeRDP changes, and is not itself load-bearing for the decision above.)
fn counted_len(payload_len: usize) -> u32 {
    u32::try_from(payload_len)
        .unwrap_or(u32::MAX)
        .saturating_add(AUTO_DETECT_HEADER_LEN)
}

/// Reported as `timeDelta` when a connect-time bandwidth window was not timed.
/// See [`counted_len`]'s doc for why an untimed window is reported at all.
///
/// One millisecond rather than zero, because a server computing
/// `byteCount * 8 / timeDelta` divides by it ([MS-RDPBCGR] 3.3.5.14). It also
/// floors a window that was timed and elapsed in under a millisecond, where it is
/// a real bound rather than a stand-in.
const UNMEASURABLE_INTERVAL_MS: u32 = 1;

/// Outcome of a single multitransport bootstrapping request, passed to
/// [`ClientConnector::complete_multitransport()`].
///
/// The connector uses this to build the response PDU internally, carrying the
/// request ID from the server's original request. The request's 16-byte
/// security cookie is not echoed here: it binds the UDP transport itself, not
/// the main-channel response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultitransportResult {
    /// UDP transport was established successfully (`S_OK`).
    Success,
    /// UDP transport failed. The `u32` is the HRESULT error code (typically
    /// [`MultitransportResponsePdu::E_ABORT`](rdp::multitransport::MultitransportResponsePdu::E_ABORT)).
    Failure(u32),
}

/// Why a runtime-defined static virtual channel could not be registered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicStaticChannelAttachError {
    /// The negotiated static-channel key space has no remaining entries.
    ChannelLimitReached,
    /// Another static channel already uses the requested channel name.
    DuplicateChannelName,
}

#[derive(Debug)]
pub struct ConnectionResult {
    pub io_channel_id: u16,
    pub user_channel_id: u16,
    /// MCS channel ID of the message channel, when one was negotiated.
    pub message_channel_id: Option<u16>,
    pub share_id: u32,
    pub static_channels: StaticChannelSet,
    pub desktop_size: DesktopSize,
    /// The server's Input capability flags from the Server Demand Active PDU.
    ///
    /// Per [MS-RDPBCGR] 2.2.8.1.2, fast-path input events may only be sent when
    /// `INPUT_FLAG_FASTPATH_INPUT` or `INPUT_FLAG_FASTPATH_INPUT2` is present; some
    /// servers (e.g. VirtualBox VRDP) close the connection on unsolicited fast-path
    /// input, so clients should fall back to slow-path input PDUs when neither flag
    /// is set.
    ///
    /// [MS-RDPBCGR]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpbcgr/b8e7c588-51cb-455b-bb73-92d480903133
    pub input_flags: rdp::capability_sets::InputFlags,
    pub enable_server_pointer: bool,
    pub pointer_software_rendering: bool,
    /// Whether the server permits client Refresh Rect PDUs for visual recovery.
    pub refresh_rect_support: bool,
    /// Whether the server permits Suppress Output PDUs for visual recovery.
    pub suppress_output_support: bool,
    /// The Window List support level negotiated with the server.
    ///
    /// `None` means Window List was absent or disabled, so windowing orders
    /// retain ordinary desktop-session handling.
    pub window_support_level: Option<WindowSupportLevel>,
    /// The monitor layout reported by the server during connection finalization.
    pub monitor_layout: Option<rdp::finalization_messages::MonitorLayoutPdu>,
    /// Factory for producing connection activation sequences.
    ///
    /// Used to drive the [Deactivation-Reactivation Sequence] when a Server Deactivate All PDU is
    /// received: produce a fresh sequence, drive it to completion, then drop it.
    ///
    /// [Deactivation-Reactivation Sequence]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpbcgr/dfc234ce-481a-4674-9a5d-2a7bafb14432
    pub activation_factory: ConnectionActivationFactory,
    /// The bulk compression type that was negotiated, if any.
    pub compression_type: Option<rdp::client_info::CompressionType>,
}

#[derive(Default, Debug)]
#[non_exhaustive]
pub enum ClientConnectorState {
    #[default]
    Consumed,

    ConnectionInitiationSendRequest,
    ConnectionInitiationWaitConfirm {
        requested_protocol: nego::SecurityProtocol,
    },
    EnhancedSecurityUpgrade {
        selected_protocol: nego::SecurityProtocol,
    },
    Credssp {
        selected_protocol: nego::SecurityProtocol,
    },
    BasicSettingsExchangeSendInitial {
        selected_protocol: nego::SecurityProtocol,
    },
    BasicSettingsExchangeWaitResponse {
        connect_initial: mcs::ConnectInitial,
    },
    ChannelConnection {
        io_channel_id: u16,
        channel_connection: ChannelConnectionSequence,
    },
    /// Standard RDP Security with RC4: send the client random encrypted with the server public
    /// key and arm [`Config::legacy_security`], MS-RDPBCGR 5.3.2.
    SecurityExchange {
        io_channel_id: u16,
        user_channel_id: u16,
    },
    SecureSettingsExchange {
        io_channel_id: u16,
        user_channel_id: u16,
    },
    ConnectTimeAutoDetection {
        io_channel_id: u16,
        user_channel_id: u16,
    },
    LicensingExchange {
        io_channel_id: u16,
        user_channel_id: u16,
        license_exchange: LicenseExchangeSequence,
    },
    /// Waiting for either an Initiate Multitransport Request or the Demand
    /// Active that ends the optional bootstrapping phase.
    ///
    /// The server may send 0, 1, or 2 requests, and there is no end marker for
    /// the set: it is not obliged to send Demand Active before the client acts
    /// on a request it has already sent. So each request is surfaced to the
    /// caller the moment it decodes, and the connector comes back here for the
    /// next PDU rather than trying to collect a batch it cannot know the size
    /// of. A PDU on the I/O channel is the Demand Active and ends the phase.
    MultitransportBootstrapping {
        io_channel_id: u16,
        user_channel_id: u16,
        /// MCS message channel negotiated during GCC, when the server offered
        /// one. Multitransport travels on it in both directions per
        /// MS-RDPBCGR 2.2.15.1 and 2.2.15.2, so it is both the channel inbound
        /// requests arrive on and the channel responses go out on. `None` means
        /// the server never offered one, in which case no request can be valid.
        message_channel_id: Option<u16>,
        /// How many requests have been surfaced so far, to enforce the cap in
        /// MS-RDPBCGR 2.2.15.1 now that they are handled one at a time.
        requests_seen: usize,
    },
    /// A single Initiate Multitransport Request has been surfaced and the
    /// connector is waiting for the caller to establish that UDP transport
    /// (RDPEUDP2 + TLS + RDPEMT) or decline it.
    ///
    /// Call [`ClientConnector::complete_multitransport()`] or
    /// [`ClientConnector::skip_multitransport()`] to advance. Either returns
    /// the connector to [`Self::MultitransportBootstrapping`] to read whatever
    /// the server sends next, which may be a second request or the Demand
    /// Active.
    ///
    /// On the wire, TCP and UDP negotiation happen in parallel: the UDP
    /// transport is established alongside the ongoing TCP handshake, and
    /// its completion is a signal to the dynamic-channel layer that
    /// subsequent channels may migrate to UDP. The connector's suspension
    /// here is a Rust-API affordance, not a spec-mandated TCP pause.
    MultitransportPending {
        io_channel_id: u16,
        user_channel_id: u16,
        /// MCS message channel the Initiate Multitransport Response must go out
        /// on; see the same field on [`Self::MultitransportBootstrapping`].
        message_channel_id: Option<u16>,
        /// The request awaiting the caller's outcome.
        request: rdp::multitransport::MultitransportRequestPdu,
        /// Carried through so the cap survives the round trip through the
        /// caller.
        requests_seen: usize,
        /// Whether both peers advertised Soft-Sync, captured when this state was
        /// entered. Combined with the reported outcome this decides whether the
        /// completion and skip paths emit an Initiate Multitransport Response:
        /// a failure is always reported, while success is withheld unless
        /// Soft-Sync was negotiated.
        soft_sync: bool,
    },
    CapabilitiesExchange {
        connection_activation: ConnectionActivationSequence,
    },
    ConnectionFinalization {
        connection_activation: ConnectionActivationSequence,
    },
    Connected {
        result: ConnectionResult,
    },
}

impl State for ClientConnectorState {
    fn name(&self) -> &'static str {
        match self {
            Self::Consumed => "Consumed",
            Self::ConnectionInitiationSendRequest => "ConnectionInitiationSendRequest",
            Self::ConnectionInitiationWaitConfirm { .. } => "ConnectionInitiationWaitResponse",
            Self::EnhancedSecurityUpgrade { .. } => "EnhancedSecurityUpgrade",
            Self::Credssp { .. } => "Credssp",
            Self::BasicSettingsExchangeSendInitial { .. } => "BasicSettingsExchangeSendInitial",
            Self::BasicSettingsExchangeWaitResponse { .. } => "BasicSettingsExchangeWaitResponse",
            Self::ChannelConnection { .. } => "ChannelConnection",
            Self::SecurityExchange { .. } => "SecurityExchange",
            Self::SecureSettingsExchange { .. } => "SecureSettingsExchange",
            Self::ConnectTimeAutoDetection { .. } => "ConnectTimeAutoDetection",
            Self::LicensingExchange { .. } => "LicensingExchange",
            Self::MultitransportBootstrapping { .. } => "MultitransportBootstrapping",
            Self::MultitransportPending { .. } => "MultitransportPending",
            Self::CapabilitiesExchange {
                connection_activation, ..
            } => connection_activation.state().name(),
            Self::ConnectionFinalization {
                connection_activation, ..
            } => connection_activation.state().name(),
            Self::Connected { .. } => "Connected",
        }
    }

    fn is_terminal(&self) -> bool {
        matches!(self, Self::Connected { .. })
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

#[expect(
    clippy::partial_pub_fields,
    reason = "server response flags are negotiated internally and must not expand the public connector construction API; the connect-time bandwidth accumulators are likewise internal to the measurement, and exposing them would let a caller break the Start/Payload/Stop invariant"
)]
#[derive(Debug)]
pub struct ClientConnector {
    pub config: Config,
    pub state: ClientConnectorState,
    /// The client address to be used in the Client Info PDU.
    pub client_addr: SocketAddr,
    pub static_channels: StaticChannelSet,
    /// MCS message channel ID assigned by the server, once negotiated.
    pub message_channel_id: Option<u16>,
    /// What the Security Exchange needs from the server's GCC response, when it demands RC4.
    legacy_security_params: Option<LegacySecurityParams>,
    /// TESSERA PATCH — GCC Server Security Data certificate, kept for the license exchange
    /// (the server may omit its own copy under Standard RDP Security). See rdp/ironrdp-fork.md.
    legacy_server_certificate: Option<ServerCertificate>,
    cluster_data: Option<gcc::ClientClusterData>,
    load_balance_info: Option<String>,
    /// X.224 negotiation flags supplied by the server.
    response_flags: nego::ResponseFlags,
    /// Multitransport flags the server advertised in its GCC
    /// `MultiTransportChannelData` block, if it sent one. Retained because
    /// MS-RDPBCGR 2.2.15.2 permits an `S_OK` response only to a server that
    /// advertised `SOFTSYNC_TCP_TO_UDP`, so the outcome reported back depends on
    /// what both peers advertised.
    pub server_multitransport_flags: Option<gcc::MultiTransportFlags>,
    /// Auto-reconnect cookie from a previous session, when reconnecting.
    ///
    /// Set via [`ClientConnector::with_auto_reconnect_cookie`].
    pub auto_reconnect_cookie: Option<ServerAutoReconnect>,
    /// Start of the in-flight connect-time bandwidth measurement window.
    ///
    /// Set when the server's Bandwidth Measure Start arrives, and only when the
    /// driver reported an arrival time for it. Cleared when the matching Stop is
    /// answered. `None` therefore means no window is open, whether because no Start
    /// was seen or because this driver does not observe time at all.
    connect_time_bw_started_at: Option<MonotonicInstant>,
    /// Bytes seen in the open window, accumulated across Payload messages.
    ///
    /// Only accumulated while a window is open, since a total with no interval to
    /// divide it by is not a measurement of anything.
    connect_time_bw_bytes: u32,
    /// How many message-channel PDUs multitransport bootstrapping has skipped
    /// for not being multitransport requests. Feeds nothing but
    /// [`log_skipped_non_multitransport_pdu`]'s `debug!`/`warn!` choice.
    multitransport_skip_count: u32,
}

/// Server parameters taken from the SC_SECURITY block for the Security Exchange.
#[derive(Debug)]
struct LegacySecurityParams {
    method: gcc::EncryptionMethod,
    level: gcc::EncryptionLevel,
    server_random: [u8; 32],
    public_key_der: Vec<u8>,
    server_certificate: ServerCertificate,
}

impl ClientConnector {
    pub fn new(config: Config, client_addr: SocketAddr) -> Self {
        Self {
            config,
            state: ClientConnectorState::ConnectionInitiationSendRequest,
            client_addr,
            static_channels: StaticChannelSet::new(),
            message_channel_id: None,
            legacy_security_params: None,
            legacy_server_certificate: None,
            cluster_data: None,
            load_balance_info: None,
            response_flags: nego::ResponseFlags::empty(),
            server_multitransport_flags: None,
            auto_reconnect_cookie: None,
            connect_time_bw_started_at: None,
            connect_time_bw_bytes: 0,
            multitransport_skip_count: 0,
        }
    }

    /// Attempt to resume a previous session using its auto-reconnect cookie.
    ///
    /// The cookie is handed to the client by the server in a Save Session Info
    /// PDU ([MS-RDPBCGR] 2.2.10.1) and is bound to one session. Supplying it here
    /// makes the connector send the derived Client Auto-Reconnect Packet
    /// ([MS-RDPBCGR] 2.2.4.3) in the Client Info PDU, which lets the server
    /// reattach the session without prompting for credentials again
    /// ([MS-RDPBCGR] 1.3.1.5).
    ///
    /// The server regenerates the cookie whenever a client connects and again at
    /// hourly intervals ([MS-RDPBCGR] 3.3.6.2), so pass the most recent one
    /// received. A stale or absent cookie is not an error: the server falls back
    /// to a normal logon.
    #[must_use]
    pub fn with_auto_reconnect_cookie(mut self, cookie: ServerAutoReconnect) -> Self {
        self.auto_reconnect_cookie = Some(cookie);
        self
    }

    /// Add GCC Client Cluster Data to advertise or request server-session redirection.
    #[must_use]
    pub fn with_cluster_data(mut self, cluster_data: gcc::ClientClusterData) -> Self {
        self.cluster_data = Some(cluster_data);
        self
    }

    /// Set opaque load-balancing data for the initial X.224 Connection Request.
    #[must_use]
    pub fn with_load_balance_info(mut self, load_balance_info: String) -> Self {
        self.load_balance_info = Some(load_balance_info);
        self
    }

    /// Send the initial X.224 request with an explicit security protocol set.
    pub fn initiate_with_security_protocol(
        &mut self,
        security_protocol: nego::SecurityProtocol,
        output: &mut WriteBuf,
    ) -> ConnectorResult<Written> {
        if !matches!(self.state, ClientConnectorState::ConnectionInitiationSendRequest) {
            return Err(reason_err!("Initiation", "connection initiation has already started"));
        }

        let enabled_protocols = self.enabled_security_protocols()?;
        if !enabled_protocols.contains(security_protocol) {
            return Err(reason_err!(
                "Initiation",
                "requested security protocols {security_protocol} are not enabled by connector configuration",
            ));
        }

        self.state = ClientConnectorState::Consumed;
        self.encode_connection_request(security_protocol, output)
    }

    fn enabled_security_protocols(&self) -> ConnectorResult<nego::SecurityProtocol> {
        let mut security_protocol = nego::SecurityProtocol::empty();

        if self.config.enable_tls {
            security_protocol.insert(nego::SecurityProtocol::SSL);
        }
        if self.config.enable_credssp {
            // https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpbcgr/902b090b-9cb3-4efc-92bf-ee13373371e3
            // PROTOCOL_HYBRID "SHOULD" also set PROTOCOL_SSL, but it is not a MUST.
            // IronRDP intentionally omits SSL unless enable_tls is set so the server
            // cannot silently downgrade NLA to TLS-only.
            security_protocol.insert(nego::SecurityProtocol::HYBRID | nego::SecurityProtocol::HYBRID_EX);
        }

        // PROTOCOL_RDP (empty flags) is standard RDP security: either ENCRYPTION_LEVEL_NONE or
        // RC4 via the Security Exchange (which needs `Config::legacy_security`). Keep it opt-in so
        // `enable_tls = false` + `enable_credssp = false` cannot silently open a plaintext
        // TCP session; local named-pipe transports and the explicit legacy retry set
        // `enable_standard_rdp_security`.
        if security_protocol.is_standard_rdp_security() {
            if !self.config.enable_standard_rdp_security {
                return Err(reason_err!("Initiation", "standard RDP security is not supported"));
            }
            debug!("Advertising standard RDP security (PROTOCOL_RDP / no enhanced protocols)");
        }

        Ok(security_protocol)
    }

    /// Validates the server's SC_SECURITY block against what a standard-security client supports.
    ///
    /// Returns `None` for `ENCRYPTION_LEVEL_NONE` when no legacy handle is configured (named-pipe
    /// transports), which needs no Security Exchange. With a handle the client offered RC4, so a
    /// server selecting no encryption is rejected instead of silently sending data in cleartext.
    fn legacy_security_params_from(
        &self,
        security: &gcc::ServerSecurityData,
    ) -> ConnectorResult<Option<LegacySecurityParams>> {
        use gcc::{EncryptionLevel, EncryptionMethod};

        if security.encryption_level == EncryptionLevel::None {
            if self.config.legacy_security.is_some() {
                return Err(reason_err!(
                    "Initiation",
                    "server selected no encryption for legacy RDP security"
                ));
            }
            return Ok(None);
        }
        if security.encryption_level == EncryptionLevel::Fips
            || security.encryption_method.contains(EncryptionMethod::FIPS)
        {
            return Err(reason_err!(
                "Initiation",
                "server requires FIPS encryption, which Tessera does not support"
            ));
        }
        if self.config.legacy_security.is_none() {
            return Err(reason_err!("SecurityExchange", "legacy security handle missing"));
        }

        let server_random = security
            .server_random
            .ok_or_else(|| reason_err!("SecurityExchange", "server random is missing"))?;
        let certificate = decode::<ServerCertificate>(&security.server_cert).map_err(ConnectorError::decode)?;

        Ok(Some(LegacySecurityParams {
            method: security.encryption_method,
            level: security.encryption_level,
            server_random,
            public_key_der: server_public_key(&certificate)?,
            server_certificate: certificate,
        }))
    }

    fn encode_connection_request(
        &mut self,
        security_protocol: nego::SecurityProtocol,
        output: &mut WriteBuf,
    ) -> ConnectorResult<Written> {
        let connection_request = nego::ConnectionRequest {
            nego_data: if self.load_balance_info.is_none() {
                self.config.request_data.clone().or_else(|| {
                    self.config
                        .credentials
                        .username()
                        .map(|username| nego::NegoRequestData::cookie(username.to_owned()))
                })
            } else {
                None
            },
            flags: nego::RequestFlags::empty(),
            protocol: security_protocol,
            correlation_info: None,
        };

        debug!(message = ?connection_request, "Send");

        let written = if let Some(load_balance_info) = &self.load_balance_info {
            let request = nego::ConnectionRequestWithOpaqueRoutingToken {
                request: connection_request,
                routing_token: nego::OpaqueRoutingToken(load_balance_info.clone()),
            };
            ironrdp_core::encode_buf(&X224(request), output)
        } else {
            ironrdp_core::encode_buf(&X224(connection_request), output)
        }
        .map_err(ConnectorError::encode)?;
        self.state = ClientConnectorState::ConnectionInitiationWaitConfirm {
            requested_protocol: security_protocol,
        };
        Written::from_size(written)
    }

    /// Whether Soft-Sync (`SOFTSYNC_TCP_TO_UDP`) was mutually advertised, meaning
    /// both peers set the flag in their GCC `MultiTransportChannelData` block.
    ///
    /// This does not by itself decide whether a response is sent. It gates
    /// success only: per [\[MS-RDPBCGR\] 2.2.15.2] `S_OK` "MUST only be sent to a
    /// server that advertises the SOFTSYNC_TCP_TO_UDP flag", while a failure is
    /// reported either way. See [`Self::multitransport_response_channel`].
    ///
    /// [\[MS-RDPBCGR\] 2.2.15.2]: https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-rdpbcgr/44044233-e498-46f8-8e16-1ffa595a8e8b
    fn soft_sync_negotiated(&self) -> bool {
        fn advertised(flags: Option<gcc::MultiTransportFlags>) -> bool {
            flags.is_some_and(|flags| flags.contains(gcc::MultiTransportFlags::SOFT_SYNC_TCP_TO_UDP))
        }

        advertised(self.config.multitransport_flags) && advertised(self.server_multitransport_flags)
    }

    #[must_use]
    pub fn with_static_channel<T>(mut self, channel: T) -> Self
    where
        T: SvcClientProcessor + 'static,
    {
        self.attach_static_channel(channel);
        self
    }

    pub fn attach_static_channel<T>(&mut self, channel: T)
    where
        T: SvcClientProcessor + 'static,
    {
        let channel_name = channel.channel_name();
        let channel_key = StaticChannelKey::Typed(TypeId::of::<T>());
        if self.static_channels.get_by_type::<T>().is_none() && self.static_channels.len() >= MAX_STATIC_CHANNELS {
            warn!(max_channels = MAX_STATIC_CHANNELS, "Static channel limit reached");
            return;
        }
        if let Some((existing_key, _)) = self.static_channels.get_by_channel_name_key(&channel_name)
            && existing_key != channel_key
        {
            warn!(?channel_name, "Static channel name is already registered");
            return;
        }
        self.static_channels.insert(channel);
    }

    /// Attaches a runtime-defined static virtual channel.
    ///
    /// This permits multiple instances of the same processor type, each with its own negotiated
    /// channel name. `false` means the static-channel limit was reached or the name is already
    /// registered.
    pub fn attach_dynamic_static_channel<T>(&mut self, channel: T) -> bool
    where
        T: SvcClientProcessor + 'static,
    {
        self.try_attach_dynamic_static_channel(channel).is_ok()
    }

    /// Attaches a runtime-defined static virtual channel, returning the reason when it cannot be
    /// registered.
    pub fn try_attach_dynamic_static_channel<T>(&mut self, channel: T) -> Result<(), DynamicStaticChannelAttachError>
    where
        T: SvcClientProcessor + 'static,
    {
        let channel_name = channel.channel_name();
        if self.static_channels.len() >= MAX_STATIC_CHANNELS {
            return Err(DynamicStaticChannelAttachError::ChannelLimitReached);
        }
        if self.static_channels.get_by_channel_name_key(&channel_name).is_some() {
            return Err(DynamicStaticChannelAttachError::DuplicateChannelName);
        }
        self.static_channels
            .insert_dynamic(channel)
            .map(|_| ())
            .ok_or(DynamicStaticChannelAttachError::ChannelLimitReached)
    }

    pub fn get_static_channel_processor<T>(&mut self) -> Option<&T>
    where
        T: SvcClientProcessor + 'static,
    {
        self.static_channels
            .get_by_type::<T>()
            .and_then(|channel| channel.channel_processor_downcast_ref())
    }

    pub fn get_static_channel_processor_mut<T>(&mut self) -> Option<&mut T>
    where
        T: SvcClientProcessor + 'static,
    {
        self.static_channels
            .get_by_type_mut::<T>()
            .and_then(|channel| channel.channel_processor_downcast_mut())
    }

    pub fn should_perform_security_upgrade(&self) -> bool {
        matches!(self.state, ClientConnectorState::EnhancedSecurityUpgrade { .. })
    }

    /// Advance past [`ClientConnectorState::EnhancedSecurityUpgrade`] after TLS is already done.
    ///
    /// # Panics
    ///
    /// Panics if state is not [ClientConnectorState::EnhancedSecurityUpgrade].
    pub fn mark_security_upgrade_as_done(&mut self) {
        assert!(self.should_perform_security_upgrade());
        self.step(&[], None, &mut WriteBuf::new())
            .expect("transition to next state");
        debug_assert!(!self.should_perform_security_upgrade());
    }

    pub fn should_perform_credssp(&self) -> bool {
        matches!(self.state, ClientConnectorState::Credssp { .. })
    }

    /// Advance past [`ClientConnectorState::Credssp`] after NLA is already done.
    ///
    /// # Panics
    ///
    /// Panics if state is not [ClientConnectorState::Credssp].
    pub fn mark_credssp_as_done(&mut self) {
        assert!(self.should_perform_credssp());
        let res = self
            .step(&[], None, &mut WriteBuf::new())
            .expect("transition to next state");
        debug_assert!(!self.should_perform_credssp());
        assert_eq!(res, Written::Nothing);
    }

    /// Returns `true` when the server has sent an Initiate Multitransport
    /// Request and the connector is waiting for the application to either
    /// establish that UDP transport or decline it.
    ///
    /// The application should:
    ///
    /// 1. Call [`multitransport_request()`](Self::multitransport_request) to
    ///    get the server's request
    /// 2. Establish UDP transport (RDPEUDP2 + TLS + RDPEMT), or decide not to
    /// 3. Call [`complete_multitransport()`](Self::complete_multitransport) with
    ///    the [`MultitransportResult`], or
    ///    [`skip_multitransport()`](Self::skip_multitransport) to decline
    ///
    /// This can come round more than once. MS-RDPBCGR 2.2.15.1 permits two
    /// requests, one per transport protocol, and each is surfaced on its own
    /// as soon as it decodes rather than batched, because the server is not
    /// obliged to announce that it has finished sending them.
    pub fn should_perform_multitransport(&self) -> bool {
        matches!(self.state, ClientConnectorState::MultitransportPending { .. })
    }

    /// Returns the multitransport request PDU awaiting an outcome.
    ///
    /// `None` unless
    /// [`should_perform_multitransport()`](Self::should_perform_multitransport)
    /// returns `true`.
    pub fn multitransport_request(&self) -> Option<&rdp::multitransport::MultitransportRequestPdu> {
        match &self.state {
            ClientConnectorState::MultitransportPending { request, .. } => Some(request),
            _ => None,
        }
    }

    /// Report the outcome of the multitransport request currently surfaced by
    /// [`multitransport_request()`](Self::multitransport_request).
    ///
    /// The connector builds the response PDU internally from the stored request
    /// ID, sends it on the MCS message channel when one is owed for this outcome,
    /// and returns to reading. A failure is always reported; success is withheld
    /// unless Soft-Sync was negotiated, per MS-RDPBCGR 2.2.15.2. The next PDU may be a second request
    /// or the Demand Active that ends bootstrapping; either way the caller does
    /// not have to know which.
    ///
    /// Returns an error if the connector is not in `MultitransportPending`
    /// state.
    pub fn complete_multitransport(
        &mut self,
        result: MultitransportResult,
        output: &mut WriteBuf,
    ) -> ConnectorResult<Written> {
        self.respond_to_multitransport("complete_multitransport", result, output)
    }

    /// Decline the multitransport request currently surfaced.
    ///
    /// Use this when the application doesn't support or doesn't want UDP
    /// transport. This reports `E_ABORT`, which MS-RDPBCGR 3.2.5.15.1 asks for
    /// whenever the client cannot initiate the sideband channel, with no
    /// Soft-Sync condition attached; the server then continues TCP-only.
    ///
    /// Returns an error if the connector is not in `MultitransportPending`
    /// state.
    pub fn skip_multitransport(&mut self, output: &mut WriteBuf) -> ConnectorResult<Written> {
        self.respond_to_multitransport(
            "skip_multitransport",
            MultitransportResult::Failure(rdp::multitransport::MultitransportResponsePdu::E_ABORT),
            output,
        )
    }

    /// The channel an Initiate Multitransport Response goes out on, or `None`
    /// when no response is owed.
    ///
    /// Which of the two applies is decided by the outcome as well as the mode.
    /// MS-RDPBCGR 3.2.5.15.1 asks for a response whenever the client could not
    /// initiate the sideband channel, with no Soft-Sync condition, and requires
    /// one either way once Soft-Sync is negotiated. 2.2.15.2 restricts only
    /// `S_OK`, which "MUST only be sent to a server that advertises the
    /// SOFTSYNC_TCP_TO_UDP flag". So a failure is reported whenever there is a
    /// channel to report it on, and only success is withheld.
    ///
    /// Under Soft-Sync the message channel is presupposed, and falling back to
    /// the I/O channel would put the response somewhere the server is not
    /// reading, so its absence is an error rather than a reason to improvise.
    ///
    /// Borrows rather than consuming, so the caller can resolve this while the
    /// connector is still in a state it can act on.
    fn multitransport_response_channel(&self, result: &MultitransportResult) -> ConnectorResult<Option<u16>> {
        let ClientConnectorState::MultitransportPending {
            message_channel_id,
            soft_sync,
            ..
        } = &self.state
        else {
            return Ok(None);
        };

        match (*soft_sync, result) {
            // Soft-Sync obliges a response either way, and presupposes the
            // message channel. Falling back to the I/O channel would put the
            // response somewhere the server is not reading, so its absence is an
            // error rather than a reason to improvise.
            (true, _) => message_channel_id
                .ok_or_else(|| {
                    general_err!("Soft-Sync was negotiated but the server never offered an MCS message channel")
                })
                .map(Some),
            // `S_OK` is the one value 2.2.15.2 forbids here, so success and only
            // success is withheld. The outcome is still consumed and the
            // handshake proceeds, so a caller that established the transport does
            // not have to know which mode is in play.
            (false, MultitransportResult::Success) => Ok(None),
            // A failure is still reported: 3.2.5.15.1 asks for it whenever the
            // client could not initiate the channel, with no Soft-Sync condition.
            // It is a SHOULD, so a missing message channel means staying silent
            // rather than failing a connection over an optional report. In
            // practice one exists, since 2.2.15.1 puts the request on it.
            (false, MultitransportResult::Failure(_)) => Ok(*message_channel_id),
        }
    }

    /// Shared body of [`Self::complete_multitransport`] and
    /// [`Self::skip_multitransport`]: declining is just an `E_ABORT` outcome,
    /// so the two differ only in the HRESULT they report.
    fn respond_to_multitransport(
        &mut self,
        caller: &str,
        result: MultitransportResult,
        output: &mut WriteBuf,
    ) -> ConnectorResult<Written> {
        // The state is read, never taken. Everything this needs is a scalar, so
        // nothing has to be moved out of `self.state`, and the transition at the
        // end is the only mutation. That makes state preservation structural: an
        // error anywhere above it leaves the connector exactly as it was, so the
        // caller can still see what failed and decline. Taking the state up front
        // and failing afterwards would leave it `Consumed`, with the error having
        // destroyed the state needed to act on it.
        let ClientConnectorState::MultitransportPending {
            io_channel_id,
            user_channel_id,
            message_channel_id,
            request,
            requests_seen,
            ..
        } = &self.state
        else {
            return Err(reason_err!(
                "MultitransportPending",
                "{caller} called outside MultitransportPending state",
            ));
        };
        let (io_channel_id, user_channel_id, message_channel_id, requests_seen) =
            (*io_channel_id, *user_channel_id, *message_channel_id, *requests_seen);
        let request_id = request.request_id;

        let response_channel = self.multitransport_response_channel(&result)?;

        // Whether a response is owed at all is decided by
        // `multitransport_response_channel`, which weighs the outcome against
        // Soft-Sync. Either way the outcome is consumed and the handshake
        // proceeds.
        let total_written = if let Some(response_channel) = response_channel {
            let response = match result {
                MultitransportResult::Success => rdp::multitransport::MultitransportResponsePdu::success(request_id),
                MultitransportResult::Failure(hr) => multitransport_response(request_id, hr),
            };

            encode_send_data_request(user_channel_id, response_channel, &response, output)?
        } else {
            0
        };

        // Back to reading. The server may send another request or the Demand
        // Active; nothing here needs to predict which.
        self.state = ClientConnectorState::MultitransportBootstrapping {
            io_channel_id,
            user_channel_id,
            message_channel_id,
            requests_seen,
        };

        // Nothing goes on the wire when no response is owed, and `from_size`
        // rejects a zero length.
        if total_written == 0 {
            Ok(Written::Nothing)
        } else {
            Written::from_size(total_written)
        }
    }

    fn respond_to_connect_time_autodetect(
        &mut self,
        request: rdp::autodetect::AutoDetectRequest,
        received_at: Option<MonotonicInstant>,
        message_channel_id: u16,
        user_channel_id: u16,
        output: &mut WriteBuf,
    ) -> ConnectorResult<Written> {
        use ironrdp_pdu::rdp::autodetect::{
            AutoDetectRequest, AutoDetectResponse, AutoDetectRspPdu, BW_RESULTS_CONNECT_TIME, BW_START_CONNECT_TIME,
            BW_STOP_CONNECT_TIME,
        };

        match request {
            AutoDetectRequest::RttRequest { sequence_number, .. } => {
                let response = AutoDetectRspPdu::new(AutoDetectResponse::RttResponse { sequence_number });
                let written = encode_send_data_request(user_channel_id, message_channel_id, &response, output)?;
                Written::from_size(written)
            }
            // Start opens the measurement window ([MS-RDPBCGR] 2.2.14.1.2). No reply is
            // due; we only note when it arrived.
            //
            // Only the connect-time variant belongs to this phase. [MS-RDPBCGR]
            // 3.2.5.14 gives 0x0014 and 0x0114, the reliable and lossy UDP Starts, a
            // different procedure: they accumulate every byte received rather than
            // just the Bandwidth Measure messages, and they are answered on a
            // multitransport channel. Opening a connect-time window for one would
            // measure the wrong thing and answer on the wrong channel, so they are
            // left alone here.
            //
            // A driver that reports no arrival time cannot time this window, so it does
            // not open one. That keeps the two unmeasurable situations distinct: a
            // window that was timed and turned out to be short is still a measurement,
            // while a driver with no clock never took one.
            AutoDetectRequest::BandwidthMeasureStart { request_type, .. } if request_type == BW_START_CONNECT_TIME => {
                self.connect_time_bw_started_at = received_at;
                self.connect_time_bw_bytes = 0;
                Ok(Written::Nothing)
            }
            // Payload carries the bytes whose transfer is being timed ([MS-RDPBCGR]
            // 2.2.14.1.3). No reply is due; accumulate so Stop can report the total.
            // With no window open there is nothing for the total to be divided by, so
            // there is nothing worth accumulating.
            //
            // [MS-RDPBCGR] 3.2.5.14 increments the Byte Count store by payloadLength
            // plus the size of the header fields (8 bytes: headerLength, headerTypeId,
            // sequenceNumber, requestType, and payloadLength itself), not by
            // payloadLength alone. `payload.len()` is exactly payloadLength, since
            // decode reads that many bytes into it after consuming the header fields.
            AutoDetectRequest::BandwidthMeasurePayload { payload, .. } => {
                if self.connect_time_bw_started_at.is_some() {
                    let len = counted_len(payload.len());
                    self.connect_time_bw_bytes = self.connect_time_bw_bytes.saturating_add(len);
                }
                Ok(Written::Nothing)
            }
            // A connect-time Bandwidth Measure Stop ([MS-RDPBCGR] 2.2.14.1.4) warrants a
            // Bandwidth Measure Results reply ([MS-RDPBCGR] 2.2.14.2.2), and only the
            // 0x002B form is handled here; see `counted_len`'s doc for why, and for the
            // byte-count and untimed-window reasoning this arm applies below.
            //
            // The reply is mandatory, not best-effort: FreeRDP-based servers (for
            // example GNOME Remote Desktop) block in their AWAIT_BW_RESULT state until
            // they receive it and never proceed to licensing without it, so omitting it
            // stalls the whole connection.
            AutoDetectRequest::BandwidthMeasureStop {
                sequence_number,
                request_type,
                payload,
            } if request_type == BW_STOP_CONNECT_TIME => {
                let stop_bytes = payload.as_ref().map_or(0, |p| counted_len(p.len()));

                // A window normally opens and closes on the same driver, so the same
                // driver stamps both Start and this Stop. Nothing enforces that: a
                // `Framed` rebuilt between the two (leftover bytes handed to a fresh
                // `Framed`, which starts with no arrival time of its own) would open a
                // window on one driver and close it on another with no reading, landing
                // in the `(Some, None)` arm below. That arm silently drops whatever this
                // window had accumulated; the debug log makes the drop visible instead of
                // leaving it indistinguishable from the ordinary no-window case.
                let (time_delta_ms, byte_count) = match (self.connect_time_bw_started_at, received_at) {
                    (Some(started_at), Some(stopped_at)) => {
                        let measured_ms =
                            u32::try_from(stopped_at.duration_since(started_at).as_millis()).unwrap_or(u32::MAX);
                        (
                            measured_ms.max(UNMEASURABLE_INTERVAL_MS),
                            self.connect_time_bw_bytes.saturating_add(stop_bytes),
                        )
                    }
                    (Some(_), None) => {
                        debug!(
                            dropped_bytes = self.connect_time_bw_bytes,
                            "Bandwidth Measure Stop arrived with no arrival time although its window was open; \
                             dropping the accumulated count"
                        );
                        (UNMEASURABLE_INTERVAL_MS, stop_bytes)
                    }
                    (None, _) => (UNMEASURABLE_INTERVAL_MS, stop_bytes),
                };

                self.connect_time_bw_started_at = None;
                self.connect_time_bw_bytes = 0;

                let response = AutoDetectRspPdu::new(AutoDetectResponse::BandwidthMeasureResults {
                    sequence_number,
                    response_type: BW_RESULTS_CONNECT_TIME,
                    time_delta_ms,
                    byte_count,
                });
                let written = encode_send_data_request(user_channel_id, message_channel_id, &response, output)?;
                Written::from_size(written)
            }
            // A Stop reaching here with any other requestType means a nonconformant
            // server. [MS-RDPBCGR] 2.2.14.1.4 scopes 0x0429-via-Auto-Detect-Request-PDU
            // to after the RDP Connection Sequence has completed, so during connect-time
            // detection the only legitimate form on this channel is 0x002B, matched
            // above; 0x0429 as a tunneled Sub-Header and 0x0629 both belong to a
            // multitransport channel this step never sees. No reply is owed here per
            // spec, but silently dropping it leaves nothing to debug a stalled
            // connection with, so it is noted rather than swallowed like the truly
            // expected continuous variants below.
            AutoDetectRequest::BandwidthMeasureStop {
                sequence_number,
                request_type,
                ..
            } => {
                warn!(
                    sequence_number,
                    request_type, "Unexpected Bandwidth Measure Stop requestType during connect-time auto-detection"
                );
                Ok(Written::Nothing)
            }
            // The Network Characteristics Result is informational; nothing to send.
            //
            // This also catches the continuous-detection Bandwidth Measure Start,
            // answered on a multitransport channel under a different procedure.
            // Reaching it here means a server sent a continuous request during
            // connect-time detection, which [MS-RDPBCGR] 3.2.5.14 does not provide for;
            // ignoring is the conservative response.
            _ => Ok(Written::Nothing),
        }
    }
}

// TESSERA PATCH (vendored fork — see rdp/ironrdp-fork.md for the full story).
//
// Third appearance of one defect class: a PDU that is not what the current phase
// expects, fed straight into a decoder. Guard 1 covers the licensing exchange,
// guard 2 the connection activation; multitransport bootstrapping — the state
// between the two — had nothing, and that is where a real connection died.
//
// The same Windows RDS host interleaves Auto-Detect Requests here too. They
// travel on the MCS message channel, which is also where Initiate Multitransport
// Requests travel, so routing by channel cannot separate them. The observed
// payload was `[0, 16, 0, 0, 6, 0, 0, 0, 20, 0]`: flags `0x1000`
// (SEC_AUTODETECT_REQ, not SEC_TRANSPORT_REQ), headerLength 6, headerTypeId 0,
// sequenceNumber 0, requestType `0x0014`. Ten bytes handed to
// `MultitransportRequestPdu::decode`, whose fixed part is 28, failed the whole
// connection with a bare "decode error".
//
// So: check the security header before decoding, and skip anything that is not a
// multitransport request WITHOUT leaving the state — a request the server has yet
// to send is still to come, and the phase ends on the Demand Active from the I/O
// channel, which the arm below already handles. Not answering the probe is
// allowed; auto-detect is advisory and the server proceeds regardless.

/// Whether this MCS user data is an Initiate Multitransport Request at all,
/// judged by the `BasicSecurityHeader.flags` it starts with.
///
/// Deliberately reaches the same verdict from those flags that
/// [`rdp::multitransport::MultitransportRequestPdu`]'s own `decode` does
/// ([MS-RDPBCGR] 2.2.15.1): `from_bits_truncate` to tolerate unknown bits, the
/// two sequence-number flags [MS-RDPBCGR] 2.2.8.1.1.2.1 says MUST be ignored
/// masked off, and what remains compared for equality — a `contains` check would
/// accept SEC_AUTODETECT_REQ alongside. Keeping the two in step is what makes
/// this a routing decision rather than a second, weaker parser: whatever this
/// accepts, `decode` still has the final say on.
fn is_multitransport_request(user_data: &[u8]) -> bool {
    let Some(raw_flags) = user_data.get(..2) else {
        return false;
    };

    let flags =
        rdp::headers::BasicSecurityHeaderFlags::from_bits_truncate(u16::from_le_bytes([raw_flags[0], raw_flags[1]]));

    flags.difference(
        rdp::headers::BasicSecurityHeaderFlags::RESET_SEQNO | rdp::headers::BasicSecurityHeaderFlags::IGNORE_SEQNO,
    ) == rdp::headers::BasicSecurityHeaderFlags::TRANSPORT_REQ
}

/// Records a skipped message-channel PDU, escalating to `warn!` past
/// [`MULTITRANSPORT_SKIP_WARN_THRESHOLD`] so a server that never stops probing
/// is visible rather than silent.
fn log_skipped_non_multitransport_pdu(ctx: &mcs::SendDataIndicationCtx<'_>, skip_count: u32) {
    let flags = if ctx.user_data.len() >= 2 {
        u16::from_le_bytes([ctx.user_data[0], ctx.user_data[1]])
    } else {
        0
    };
    if skip_count > MULTITRANSPORT_SKIP_WARN_THRESHOLD {
        warn!(
            skip_count,
            security_header_flags = format_args!("{flags:#06x}"),
            user_data_len = ctx.user_data.len(),
            user_data = ?ctx.user_data,
            "repeatedly skipping non-multitransport PDUs during multitransport bootstrapping; still staying in this state"
        );
    } else {
        debug!(
            skip_count,
            security_header_flags = format_args!("{flags:#06x}"),
            user_data_len = ctx.user_data.len(),
            user_data = ?ctx.user_data,
            "skipping a non-multitransport PDU received during multitransport bootstrapping; staying in this state"
        );
    }
}

/// Build an Initiate Multitransport Response carrying `hr_response`.
///
/// [`MultitransportResponsePdu::success`] covers `S_OK`; every other HRESULT,
/// whether a caller-supplied failure or the `E_ABORT` the skip path sends,
/// comes through here so the security-header framing lives in one place.
fn multitransport_response(request_id: u32, hr_response: u32) -> rdp::multitransport::MultitransportResponsePdu {
    rdp::multitransport::MultitransportResponsePdu {
        security_header: rdp::headers::BasicSecurityHeader {
            flags: rdp::headers::BasicSecurityHeaderFlags::TRANSPORT_RSP,
        },
        request_id,
        hr_response,
    }
}

fn advance_licensing_exchange(
    mut license_exchange: LicenseExchangeSequence,
    io_channel_id: u16,
    user_channel_id: u16,
    message_channel_id: Option<u16>,
    input: &[u8],
    received_at: Option<MonotonicInstant>,
    output: &mut WriteBuf,
) -> ConnectorResult<(Written, ClientConnectorState)> {
    let written = license_exchange.step(input, received_at, output)?;

    let next_state = if license_exchange.state.is_terminal() {
        ClientConnectorState::MultitransportBootstrapping {
            io_channel_id,
            user_channel_id,
            message_channel_id,
            requests_seen: 0,
        }
    } else {
        ClientConnectorState::LicensingExchange {
            io_channel_id,
            user_channel_id,
            license_exchange,
        }
    };

    Ok((written, next_state))
}

impl Sequence for ClientConnector {
    fn next_pdu_hint(&self) -> Option<&dyn PduHint> {
        match &self.state {
            ClientConnectorState::Consumed => None,
            ClientConnectorState::ConnectionInitiationSendRequest => None,
            ClientConnectorState::ConnectionInitiationWaitConfirm { .. } => Some(&ironrdp_pdu::X224_HINT),
            ClientConnectorState::EnhancedSecurityUpgrade { .. } => None,
            ClientConnectorState::Credssp { .. } => None,
            ClientConnectorState::BasicSettingsExchangeSendInitial { .. } => None,
            ClientConnectorState::BasicSettingsExchangeWaitResponse { .. } => Some(&ironrdp_pdu::X224_HINT),
            ClientConnectorState::ChannelConnection { channel_connection, .. } => channel_connection.next_pdu_hint(),
            ClientConnectorState::SecurityExchange { .. } => None,
            ClientConnectorState::SecureSettingsExchange { .. } => None,
            ClientConnectorState::ConnectTimeAutoDetection { .. } => {
                // Wait for input only when a message channel was negotiated, so
                // we can receive connect-time auto-detect requests there. With a
                // message channel the server always sends a PDU next in this phase
                // (a connect-time Auto-Detect Request on the message channel, or
                // the first licensing PDU on the I/O channel), so waiting here
                // cannot stall. Without one, this state reads nothing and
                // transitions straight to licensing.
                if self.message_channel_id.is_some() {
                    Some(&ironrdp_pdu::X224_HINT)
                } else {
                    None
                }
            }
            ClientConnectorState::LicensingExchange { license_exchange, .. } => license_exchange.next_pdu_hint(),
            ClientConnectorState::MultitransportBootstrapping { .. } => Some(&ironrdp_pdu::X224_HINT),
            ClientConnectorState::MultitransportPending { .. } => None,
            ClientConnectorState::CapabilitiesExchange {
                connection_activation, ..
            } => connection_activation.next_pdu_hint(),
            ClientConnectorState::ConnectionFinalization {
                connection_activation, ..
            } => connection_activation.next_pdu_hint(),
            ClientConnectorState::Connected { .. } => None,
        }
    }

    fn state(&self) -> &dyn State {
        &self.state
    }

    fn step(
        &mut self,
        input: &[u8],
        received_at: Option<MonotonicInstant>,
        output: &mut WriteBuf,
    ) -> ConnectorResult<Written> {
        let (written, next_state) = match mem::take(&mut self.state) {
            // Invalid state
            ClientConnectorState::Consumed => {
                return Err(general_err!("connector sequence state is consumed (this is a bug)",));
            }

            //== Connection Initiation ==//
            // Exchange supported security protocols and a few other connection flags.
            ClientConnectorState::ConnectionInitiationSendRequest => {
                debug!("Connection Initiation");
                let security_protocol = self.enabled_security_protocols()?;
                let written = self.encode_connection_request(security_protocol, output)?;
                (written, mem::take(&mut self.state))
            }
            ClientConnectorState::ConnectionInitiationWaitConfirm { requested_protocol } => {
                let connection_confirm = decode::<X224<nego::ConnectionConfirm>>(input)
                    .map_err(ConnectorError::decode)
                    .map(|p| p.0)?;

                debug!(message = ?connection_confirm, "Received");

                let (flags, selected_protocol) = match connection_confirm {
                    nego::ConnectionConfirm::Response { flags, protocol } => (flags, protocol),
                    nego::ConnectionConfirm::Failure { code } => {
                        error!(?code, "Received connection failure code");
                        return Err(ConnectorError::new(
                            "negotiation failure",
                            ConnectorErrorKind::Negotiation(NegotiationFailure::from(code)),
                        ));
                    }
                };

                info!(?selected_protocol, ?flags, "Server confirmed connection");

                // PROTOCOL_RDP is encoded as an empty bitset. `intersects` is false for two empty
                // sets, so treat standard RDP security as a special case.
                let protocol_ok = if selected_protocol.is_standard_rdp_security() {
                    requested_protocol.is_standard_rdp_security()
                } else {
                    selected_protocol.intersects(requested_protocol)
                };
                if !protocol_ok {
                    return Err(reason_err!(
                        "Initiation",
                        "client advertised {requested_protocol}, but server selected {selected_protocol}",
                    ));
                }

                self.response_flags = flags;

                (
                    Written::Nothing,
                    ClientConnectorState::EnhancedSecurityUpgrade { selected_protocol },
                )
            }

            //== Upgrade to Enhanced RDP Security ==//
            // When PROTOCOL_RDP is selected there is no TLS/CredSSP front-end: the caller should
            // still invoke mark_security_upgrade_as_done() (a no-op upgrade) before continuing.
            // When SSL/HYBRID is selected, user code must perform the TLS handshake first.
            ClientConnectorState::EnhancedSecurityUpgrade { selected_protocol } => {
                let next_state = if selected_protocol.is_standard_rdp_security() {
                    debug!("Standard RDP security selected; skipping TLS and CredSSP");
                    ClientConnectorState::BasicSettingsExchangeSendInitial { selected_protocol }
                } else if selected_protocol
                    .intersects(nego::SecurityProtocol::HYBRID | nego::SecurityProtocol::HYBRID_EX)
                {
                    debug!("Begin NLA using CredSSP");
                    ClientConnectorState::Credssp { selected_protocol }
                } else {
                    debug!("CredSSP is disabled, skipping NLA");
                    ClientConnectorState::BasicSettingsExchangeSendInitial { selected_protocol }
                };

                (Written::Nothing, next_state)
            }

            //== CredSSP ==//
            ClientConnectorState::Credssp { selected_protocol } => (
                Written::Nothing,
                ClientConnectorState::BasicSettingsExchangeSendInitial { selected_protocol },
            ),

            //== Basic Settings Exchange ==//
            // Exchange basic settings including Core Data, Security Data and Network Data.
            ClientConnectorState::BasicSettingsExchangeSendInitial { selected_protocol } => {
                debug!("Basic Settings Exchange");

                let client_gcc_blocks = create_gcc_blocks(
                    &self.config,
                    self.cluster_data.as_ref(),
                    selected_protocol,
                    self.response_flags
                        .contains(nego::ResponseFlags::EXTENDED_CLIENT_DATA_SUPPORTED),
                    self.static_channels.values(),
                )?;

                let connect_initial =
                    mcs::ConnectInitial::with_gcc_blocks(client_gcc_blocks).map_err(ConnectorError::decode)?;

                debug!(message = ?connect_initial, "Send");

                let written = encode_x224_packet(&connect_initial, output)?;

                (
                    Written::from_size(written)?,
                    ClientConnectorState::BasicSettingsExchangeWaitResponse { connect_initial },
                )
            }
            ClientConnectorState::BasicSettingsExchangeWaitResponse { connect_initial } => {
                let x224_payload = decode::<X224<crate::x224::X224Data<'_>>>(input)
                    .map_err(ConnectorError::decode)
                    .map(|p| p.0)?;
                let connect_response =
                    decode::<mcs::ConnectResponse>(x224_payload.data.as_ref()).map_err(ConnectorError::decode)?;

                debug!(message = ?connect_response, "Received");

                let client_gcc_blocks = connect_initial.conference_create_request.gcc_blocks();

                let server_gcc_blocks = connect_response.conference_create_response.into_gcc_blocks();

                if client_gcc_blocks.security == gcc::ClientSecurityData::no_security() {
                    if server_gcc_blocks.security != gcc::ServerSecurityData::no_security() {
                        return Err(general_err!("can't satisfy server security settings"));
                    }
                } else {
                    self.legacy_security_params = self.legacy_security_params_from(&server_gcc_blocks.security)?;
                }

                self.message_channel_id = server_gcc_blocks
                    .message_channel
                    .as_ref()
                    .map(|data| data.mcs_message_channel_id);

                self.server_multitransport_flags = server_gcc_blocks
                    .multi_transport_channel
                    .as_ref()
                    .map(|data| data.flags);

                let static_channel_ids = server_gcc_blocks.network.channel_ids;
                let io_channel_id = server_gcc_blocks.network.io_channel;

                debug!(?static_channel_ids, io_channel_id);

                let zipped: Vec<_> = self
                    .static_channels
                    .keys()
                    .zip(static_channel_ids.iter().copied())
                    .collect();

                zipped.into_iter().for_each(|(channel, channel_id)| {
                    self.static_channels.attach_channel_id_by_key(channel, channel_id);
                });

                let skip_channel_join = server_gcc_blocks
                    .core
                    .optional_data
                    .early_capability_flags
                    .is_some_and(|c| c.contains(gcc::ServerEarlyCapabilityFlags::SKIP_CHANNELJOIN_SUPPORTED));

                (
                    Written::Nothing,
                    ClientConnectorState::ChannelConnection {
                        io_channel_id,
                        channel_connection: if skip_channel_join {
                            ChannelConnectionSequence::skip_channel_join()
                        } else {
                            let mut join_channel_ids = static_channel_ids;
                            join_channel_ids.extend(self.message_channel_id);
                            ChannelConnectionSequence::new(io_channel_id, join_channel_ids)
                        },
                    },
                )
            }

            //== Channel Connection ==//
            // Connect every individual channel.
            ClientConnectorState::ChannelConnection {
                io_channel_id,
                mut channel_connection,
            } => {
                debug!("Channel Connection");
                let written = channel_connection.step(input, received_at, output)?;

                let next_state = if let ChannelConnectionState::AllJoined { user_channel_id } = channel_connection.state
                {
                    debug_assert!(channel_connection.state.is_terminal());

                    if self.legacy_security_params.is_some() {
                        ClientConnectorState::SecurityExchange {
                            io_channel_id,
                            user_channel_id,
                        }
                    } else {
                        ClientConnectorState::SecureSettingsExchange {
                            io_channel_id,
                            user_channel_id,
                        }
                    }
                } else {
                    ClientConnectorState::ChannelConnection {
                        io_channel_id,
                        channel_connection,
                    }
                };

                (written, next_state)
            }

            //== RDP Security Commencement ==//
            // With ENCRYPTION_LEVEL_NONE no Security Exchange PDU is sent (MS-RDPBCGR 5.3.2) and
            // the connector goes straight to the Secure Settings Exchange. When the server selected
            // RC4 (40/56/128-bit), the client random is sent encrypted with the server public key
            // and the session keys are derived (5.3.4, 5.3.5). The Security Exchange PDU itself is
            // not encrypted, so the handle is armed before it is written: the codec starts in the
            // outbound phase that passes it through and encrypts everything after it. FIPS is
            // rejected when the server's GCC response is processed.
            ClientConnectorState::SecurityExchange {
                io_channel_id,
                user_channel_id,
            } => {
                debug!("Security Exchange");

                let params = self
                    .legacy_security_params
                    .take()
                    .ok_or_else(|| general_err!("security exchange parameters are missing (this is a bug)"))?;
                let handle = self
                    .config
                    .legacy_security
                    .as_ref()
                    .ok_or_else(|| reason_err!("SecurityExchange", "legacy security handle missing"))?;

                let mut client_random = [0u8; 32];
                rand::rng().fill_bytes(&mut client_random);

                let encrypted_client_random = encrypt_client_random(&client_random, &params.public_key_der)?;
                self.legacy_server_certificate = Some(params.server_certificate);
                let keys = SessionKeys::derive(&client_random, &params.server_random, params.method)?;
                handle.arm(LegacySecurityCodec::new(
                    keys,
                    io_channel_id,
                    self.message_channel_id,
                    params.level,
                ));

                let pdu = SecurityExchangePdu {
                    encrypted_client_random,
                };

                debug!(message = ?pdu, "Send");

                let written = encode_send_data_request(user_channel_id, io_channel_id, &pdu, output)?;

                (
                    Written::from_size(written)?,
                    ClientConnectorState::SecureSettingsExchange {
                        io_channel_id,
                        user_channel_id,
                    },
                )
            }

            //== Secure Settings Exchange ==//
            // Send Client Info PDU (information about supported types of compression, username, password, etc).
            ClientConnectorState::SecureSettingsExchange {
                io_channel_id,
                user_channel_id,
            } => {
                debug!("Secure Settings Exchange");

                let client_info =
                    create_client_info_pdu(&self.config, &self.client_addr, self.auto_reconnect_cookie.as_ref());

                debug!(message = ?client_info, "Send");

                let written = encode_send_data_request(user_channel_id, io_channel_id, &client_info, output)?;

                (
                    Written::from_size(written)?,
                    ClientConnectorState::ConnectTimeAutoDetection {
                        io_channel_id,
                        user_channel_id,
                    },
                )
            }

            //== Optional Connect-Time Auto-Detection ==//
            // NOTE: IronRDP is not expecting the Auto-Detect Request PDU from server.
            ClientConnectorState::ConnectTimeAutoDetection {
                io_channel_id,
                user_channel_id,
            } => {
                // The server may run Optional Connect-Time Auto-Detection on the
                // message channel before licensing ([MS-RDPBCGR] 1.3.8). When a
                // message channel was negotiated we wait for a PDU here and demux
                // by MCS channel: a PDU on the message channel is never a licensing
                // PDU, so it must not be handed to the licensing sequence. An
                // auto-detect request is answered and we keep listening; any other
                // message-channel PDU is not ours to act on in this phase and is
                // ignored. The first PDU that is not on the message channel (the
                // licensing PDU on the I/O channel) ends the phase. Without a
                // message channel nothing is read and we go straight to licensing,
                // as before.
                // Decode the inbound PDU once and demux on the MCS channel.
                let message_channel_pdu = self.message_channel_id.and_then(|message_channel_id| {
                    let mcs = decode::<X224<mcs::McsMessage<'_>>>(input).ok()?;
                    match mcs.0 {
                        mcs::McsMessage::SendDataIndication(data) if data.channel_id == message_channel_id => {
                            Some((message_channel_id, data))
                        }
                        _ => None,
                    }
                });

                if let Some((message_channel_id, data)) = message_channel_pdu {
                    if let Ok(autodetect) = decode::<rdp::autodetect::AutoDetectReqPdu>(&data.user_data) {
                        let written = self.respond_to_connect_time_autodetect(
                            autodetect.request,
                            received_at,
                            message_channel_id,
                            user_channel_id,
                            output,
                        )?;
                        (
                            written,
                            ClientConnectorState::ConnectTimeAutoDetection {
                                io_channel_id,
                                user_channel_id,
                            },
                        )
                    } else {
                        // A message-channel PDU we do not handle in this phase (per the
                        // canonical sequence multitransport bootstrap is Phase 8 and
                        // heartbeat is post-connection, both after licensing). Ignore it
                        // and keep listening rather than decoding it as a licensing PDU.
                        (
                            Written::Nothing,
                            ClientConnectorState::ConnectTimeAutoDetection {
                                io_channel_id,
                                user_channel_id,
                            },
                        )
                    }
                } else {
                    let mut license_exchange = LicenseExchangeSequence::new(
                        io_channel_id,
                        self.config.credentials.username().unwrap_or("").to_owned(),
                        self.config.domain.clone(),
                        self.config.hardware_id.unwrap_or_default(),
                        self.config
                            .license_cache
                            .clone()
                            .unwrap_or_else(|| Arc::new(NoopLicenseCache)),
                    );
                    // TESSERA PATCH — see rdp/ironrdp-fork.md.
                    if let Some(certificate) = self.legacy_server_certificate.take() {
                        license_exchange = license_exchange.with_server_certificate(certificate);
                    }
                    // If a PDU was read (message channel present) it is the first
                    // licensing PDU; advance the licensing sequence with it now,
                    // through the same helper the LicensingExchange state uses, so
                    // the terminal-state transition lives in one place. Otherwise
                    // nothing was read and the licensing sequence runs from its
                    // first step when the next PDU arrives.
                    if self.message_channel_id.is_some() {
                        advance_licensing_exchange(
                            license_exchange,
                            io_channel_id,
                            user_channel_id,
                            self.message_channel_id,
                            input,
                            received_at,
                            output,
                        )?
                    } else {
                        (
                            Written::Nothing,
                            ClientConnectorState::LicensingExchange {
                                io_channel_id,
                                user_channel_id,
                                license_exchange,
                            },
                        )
                    }
                }
            }

            //== Licensing ==//
            // Server is sending information regarding licensing.
            // Typically useful when support for more than two simultaneous connections is required (terminal server).
            ClientConnectorState::LicensingExchange {
                io_channel_id,
                user_channel_id,
                license_exchange,
            } => {
                debug!("Licensing Exchange");

                advance_licensing_exchange(
                    license_exchange,
                    io_channel_id,
                    user_channel_id,
                    self.message_channel_id,
                    input,
                    received_at,
                    output,
                )?
            }

            //== Optional Multitransport Bootstrapping ==//
            //
            // After licensing the server may send 0, 1, or 2 Initiate Multitransport
            // Request PDUs (MS-RDPBCGR 2.2.15.1), and it is under no obligation to
            // send the Demand Active before the client acts on one it has already
            // sent. There is therefore no end marker for the set, and waiting for a
            // following PDU to decide what to do with the current one can stall the
            // handshake outright. Each request is surfaced the moment it decodes,
            // per MS-RDPBCGR 3.2.5.15.1.
            //
            // Routing is by channel, then by security header. Requests travel on the
            // MCS message channel; the Demand Active is on the I/O channel and ends
            // the phase, and is never speculatively decoded as multitransport. The
            // message channel also carries auto-detect traffic, which the channel
            // alone cannot separate from a request — see `is_multitransport_request`.
            ClientConnectorState::MultitransportBootstrapping {
                io_channel_id,
                user_channel_id,
                message_channel_id,
                requests_seen,
            } => {
                let ctx = mcs::decode_send_data_indication(input).map_err(ConnectorError::decode)?;

                if Some(ctx.channel_id) == message_channel_id {
                    // TESSERA PATCH — see `is_multitransport_request` above.
                    if is_multitransport_request(ctx.user_data) {
                        let pdu = decode::<rdp::multitransport::MultitransportRequestPdu>(ctx.user_data)
                            .map_err(ConnectorError::decode)?;

                        if requests_seen >= MAX_MULTITRANSPORT_REQUESTS {
                            return Err(reason_err!(
                                "MultitransportBootstrapping",
                                "server sent more than {} multitransport requests (MS-RDPBCGR 2.2.15.1 caps the count at {})",
                                MAX_MULTITRANSPORT_REQUESTS,
                                MAX_MULTITRANSPORT_REQUESTS,
                            ));
                        }

                        debug!(
                            request_id = pdu.request_id,
                            protocol = ?pdu.requested_protocol,
                            "Received Initiate Multitransport Request"
                        );

                        // Captured on entry rather than read back at completion time: the
                        // GCC exchange carrying both peers' flags is long finished, and
                        // freezing it here keeps the response paths from depending on
                        // connector fields that could move in between.
                        let soft_sync = self.soft_sync_negotiated();

                        (
                            Written::Nothing,
                            ClientConnectorState::MultitransportPending {
                                io_channel_id,
                                user_channel_id,
                                message_channel_id,
                                request: pdu,
                                requests_seen: requests_seen + 1,
                                soft_sync,
                            },
                        )
                    } else {
                        self.multitransport_skip_count = self.multitransport_skip_count.saturating_add(1);
                        log_skipped_non_multitransport_pdu(&ctx, self.multitransport_skip_count);

                        (
                            Written::Nothing,
                            ClientConnectorState::MultitransportBootstrapping {
                                io_channel_id,
                                user_channel_id,
                                message_channel_id,
                                requests_seen,
                            },
                        )
                    }
                } else if ctx.channel_id == io_channel_id {
                    // Demand Active: bootstrapping is over, hand off to capabilities
                    // exchange with the PDU intact.
                    let mut connection_activation = ConnectionActivationSequence::new(
                        self.config.clone(),
                        io_channel_id,
                        user_channel_id,
                        message_channel_id,
                    );
                    let written = connection_activation.step(input, received_at, output)?;

                    (
                        written,
                        match connection_activation.connection_activation_state() {
                            ConnectionActivationState::ConnectionFinalization { .. } => {
                                ClientConnectorState::ConnectionFinalization { connection_activation }
                            }
                            _ => ClientConnectorState::CapabilitiesExchange { connection_activation },
                        },
                    )
                } else {
                    return Err(reason_err!(
                        "MultitransportBootstrapping",
                        "PDU on unexpected channel {} (message channel is {}, I/O channel is {})",
                        ctx.channel_id,
                        message_channel_id
                            .map(|id| id.to_string())
                            .unwrap_or_else(|| "not negotiated".to_owned()),
                        io_channel_id,
                    ));
                }
            }

            // MultitransportPending: application should call complete_multitransport()
            // or skip_multitransport() instead of step()
            ClientConnectorState::MultitransportPending { .. } => {
                return Err(general_err!(
                    "multitransport pending: call complete_multitransport() or skip_multitransport()"
                ));
            }

            //== Capabilities Exchange ==/
            // The server sends the set of capabilities it supports to the client.
            ClientConnectorState::CapabilitiesExchange {
                mut connection_activation,
            } => {
                let written = connection_activation.step(input, received_at, output)?;
                match connection_activation.connection_activation_state() {
                    ConnectionActivationState::ConnectionFinalization { .. } => (
                        written,
                        ClientConnectorState::ConnectionFinalization { connection_activation },
                    ),
                    // The inner sequence stays in CapabilitiesExchange when it receives a
                    // Server Deactivate All PDU before the Server Demand Active PDU (sent
                    // by e.g. Windows Server and gnome-remote-desktop); mirror it here and
                    // wait for the next input.
                    ConnectionActivationState::CapabilitiesExchange { .. } => (
                        written,
                        ClientConnectorState::CapabilitiesExchange { connection_activation },
                    ),
                    _ => return Err(general_err!("invalid state (this is a bug)")),
                }
            }

            //== Connection Finalization ==//
            // Client and server exchange a few PDUs in order to finalize the connection.
            // Client may send PDUs one after the other without waiting for a response in order to speed up the process.
            ClientConnectorState::ConnectionFinalization {
                mut connection_activation,
            } => {
                let written = connection_activation.step(input, received_at, output)?;

                let next_state = if !connection_activation.connection_activation_state().is_terminal() {
                    ClientConnectorState::ConnectionFinalization { connection_activation }
                } else {
                    match connection_activation.connection_activation_state() {
                        ConnectionActivationState::Finalized {
                            desktop_size,
                            share_id,
                            input_flags,
                            static_channel_chunk_size,
                            enable_server_pointer,
                            pointer_software_rendering,
                            refresh_rect_support,
                            suppress_output_support,
                            window_support_level,
                        } => {
                            let mut static_channels = mem::take(&mut self.static_channels);
                            if !static_channels.set_maximum_chunk_size(static_channel_chunk_size) {
                                return Err(general_err!("invalid static channel chunk size"));
                            }

                            ClientConnectorState::Connected {
                                result: ConnectionResult {
                                    io_channel_id: connection_activation.io_channel_id(),
                                    user_channel_id: connection_activation.user_channel_id(),
                                    message_channel_id: self.message_channel_id,
                                    share_id,
                                    static_channels,
                                    desktop_size,
                                    input_flags,
                                    enable_server_pointer,
                                    pointer_software_rendering,
                                    refresh_rect_support,
                                    suppress_output_support,
                                    window_support_level,
                                    monitor_layout: connection_activation.monitor_layout(),
                                    activation_factory: ConnectionActivationFactory::new(
                                        self.config.clone(),
                                        connection_activation.io_channel_id(),
                                        connection_activation.user_channel_id(),
                                        self.message_channel_id,
                                    ),
                                    compression_type: self.config.compression_type,
                                },
                            }
                        }
                        _ => return Err(general_err!("invalid state (this is a bug)")),
                    }
                };

                (written, next_state)
            }

            //== Connected ==//
            // The client connector job is done.
            ClientConnectorState::Connected { .. } => return Err(general_err!("already connected")),
        };

        self.state = next_state;

        Ok(written)
    }
}

/// RSA public key (PKCS#1 DER) of the server certificate.
fn server_public_key(certificate: &ServerCertificate) -> ConnectorResult<Vec<u8>> {
    certificate
        .get_public_key()
        .map_err(|e| ConnectorError::custom("server public key", e))
}

pub fn encode_send_data_request<T: Encode>(
    initiator_id: u16,
    channel_id: u16,
    user_msg: &T,
    buf: &mut WriteBuf,
) -> ConnectorResult<usize> {
    let user_data = encode_vec(user_msg).map_err(ConnectorError::encode)?;

    let pdu = mcs::SendDataRequest {
        initiator_id,
        channel_id,
        user_data: Cow::Owned(user_data),
    };

    let written = ironrdp_core::encode_buf(&X224(pdu), buf).map_err(ConnectorError::encode)?;

    Ok(written)
}

/// Device scale factor (MS-RDPBCGR 2.2.1.3.2): 100, 140 or 180 for a desktop scale factor in percent.
///
/// Must stay in step with `ironrdp_displaycontrol::pdu::DeviceScaleFactor::for_desktop_scale`.
// TESSERA PATCH (see rdp/ironrdp-fork.md in Tessera): added so the client derives the value like mstsc.
fn device_scale_factor(desktop_scale_factor: u32) -> u32 {
    match desktop_scale_factor {
        180.. => 180,
        140..=179 => 140,
        _ => 100,
    }
}

#[expect(single_use_lifetimes)] // anonymous lifetimes in `impl Trait` are unstable
fn create_gcc_blocks<'a>(
    config: &Config,
    cluster_data: Option<&gcc::ClientClusterData>,
    selected_protocol: nego::SecurityProtocol,
    extended_client_data_supported: bool,
    static_channels: impl Iterator<Item = &'a StaticVirtualChannel>,
) -> ConnectorResult<gcc::ClientGccBlocks> {
    use ironrdp_pdu::gcc::{
        ClientCoreData, ClientCoreOptionalData, ClientEarlyCapabilityFlags, ClientGccBlocks, ClientNetworkData,
        ClientSecurityData, ColorDepth, HighColorDepth, MonitorOrientation, RdpVersion, SecureAccessSequence,
        SupportedColorDepths,
    };

    let max_color_depth = config.bitmap.as_ref().map(|bitmap| bitmap.color_depth).unwrap_or(32);

    // Derive the preferred depth indicator. 32bpp has no highColorDepth value; it is
    // expressed via WANT_32_BPP_SESSION in earlyCapabilityFlags instead.
    let high_color_depth = match max_color_depth {
        15 => HighColorDepth::Rgb555Bpp16,
        16 => HighColorDepth::Rgb565Bpp16,
        24 | 32 => HighColorDepth::Bpp24,
        _ => {
            return Err(reason_err!(
                "create gcc blocks",
                "unsupported color depth: {max_color_depth}"
            ));
        }
    };

    // Advertise all colour depth capabilities unconditionally. The preferred depth is
    // expressed via highColorDepth and WANT_32_BPP_SESSION, not by restricting this
    // bitmask. This lets servers negotiate down without resetting the connection.
    let supported_color_depths = SupportedColorDepths::BPP32
        | SupportedColorDepths::BPP24
        | SupportedColorDepths::BPP16
        | SupportedColorDepths::BPP15;

    let channels = static_channels
        .map(ironrdp_svc::make_channel_definition)
        .collect::<Vec<_>>();

    Ok(ClientGccBlocks {
        core: ClientCoreData {
            version: RdpVersion::V5_PLUS,
            desktop_width: config.desktop_size.width,
            desktop_height: config.desktop_size.height,
            color_depth: ColorDepth::Bpp8, // ignored because we use the optional core data below
            sec_access_sequence: SecureAccessSequence::Del,
            keyboard_layout: config.keyboard_layout,
            client_build: config.client_build,
            client_name: config.client_name.clone(),
            keyboard_type: config.keyboard_type,
            keyboard_subtype: config.keyboard_subtype,
            keyboard_functional_keys_count: config.keyboard_functional_keys_count,
            ime_file_name: config.ime_file_name.clone(),
            optional_data: ClientCoreOptionalData {
                post_beta2_color_depth: Some(ColorDepth::Bpp8), // ignored because we set high_color_depth
                client_product_id: Some(1),
                serial_number: Some(0),
                high_color_depth: Some(high_color_depth),
                supported_color_depths: Some(supported_color_depths),
                early_capability_flags: {
                    let mut early_capability_flags = ClientEarlyCapabilityFlags::VALID_CONNECTION_TYPE
                        | ClientEarlyCapabilityFlags::SUPPORT_ERR_INFO_PDU
                        | ClientEarlyCapabilityFlags::STRONG_ASYMMETRIC_KEYS
                        | ClientEarlyCapabilityFlags::SUPPORT_NET_CHAR_AUTODETECT
                        | ClientEarlyCapabilityFlags::SUPPORT_SKIP_CHANNELJOIN;

                    // TODO(#136): support for ClientEarlyCapabilityFlags::SUPPORT_STATUS_INFO_PDU

                    if max_color_depth == 32 {
                        early_capability_flags |= ClientEarlyCapabilityFlags::WANT_32_BPP_SESSION;
                    }
                    if extended_client_data_supported {
                        early_capability_flags |= ClientEarlyCapabilityFlags::SUPPORT_MONITOR_LAYOUT_PDU;
                    }
                    if config.enable_graphics_pipeline {
                        early_capability_flags |= ClientEarlyCapabilityFlags::SUPPORT_DYN_VC_GFX_PROTOCOL;
                    }

                    Some(early_capability_flags)
                },
                dig_product_id: Some(config.dig_product_id.clone()),
                connection_type: Some(config.connection_type),
                server_selected_protocol: Some(selected_protocol),
                desktop_physical_width: Some(0),  // 0 per FreeRDP
                desktop_physical_height: Some(0), // 0 per FreeRDP
                desktop_orientation: if config.desktop_size.width > config.desktop_size.height {
                    Some(MonitorOrientation::Landscape.as_u16())
                } else {
                    Some(MonitorOrientation::Portrait.as_u16())
                },
                desktop_scale_factor: Some(config.desktop_scale_factor),
                // TESSERA PATCH (see rdp/ironrdp-fork.md in Tessera): derive the device scale factor like mstsc instead of a fixed 100.
                device_scale_factor: if config.desktop_scale_factor >= 100 && config.desktop_scale_factor <= 500 {
                    Some(device_scale_factor(config.desktop_scale_factor))
                } else {
                    Some(0)
                },
            },
        },
        // TESSERA PATCH (see rdp/ironrdp-fork.md in Tessera): offer RC4 when a legacy security handle is set.
        security: if config.enable_standard_rdp_security
            && config.legacy_security.is_some()
            && selected_protocol.is_standard_rdp_security()
        {
            ClientSecurityData::rc4()
        } else {
            ClientSecurityData::no_security()
        },
        network: if channels.is_empty() {
            None
        } else {
            Some(ClientNetworkData { channels })
        },
        cluster: cluster_data.cloned(),
        monitor: extended_client_data_supported
            .then(|| config.monitor_layout.clone())
            .flatten(),
        // Request the MCS message channel, which carries network auto-detect
        // ([MS-RDPBCGR] 2.2.14) and the multitransport / heartbeat PDUs. The
        // server assigns its ID in Server Message Channel Data.
        message_channel: extended_client_data_supported.then_some(gcc::ClientMessageChannelData),
        multi_transport_channel: extended_client_data_supported
            .then(|| {
                config
                    .multitransport_flags
                    .map(|flags| gcc::MultiTransportChannelData { flags })
            })
            .flatten(),
        monitor_extended: None,
    })
}

fn create_client_info_pdu(
    config: &Config,
    client_addr: &SocketAddr,
    auto_reconnect_cookie: Option<&ServerAutoReconnect>,
) -> rdp::ClientInfoPdu {
    use ironrdp_pdu::rdp::ClientInfoPdu;
    use ironrdp_pdu::rdp::client_info::{
        AddressFamily, ClientAutoReconnect, ClientInfo, ClientInfoFlags, CompressionType, Credentials,
        ExtendedClientInfo, ExtendedClientOptionalInfo,
    };
    use ironrdp_pdu::rdp::headers::{BasicSecurityHeader, BasicSecurityHeaderFlags};

    let security_header = BasicSecurityHeader {
        flags: BasicSecurityHeaderFlags::INFO_PKT,
    };

    // Default flags for all sessions
    let mut flags = ClientInfoFlags::MOUSE
        | ClientInfoFlags::MOUSE_HAS_WHEEL
        | ClientInfoFlags::UNICODE
        | ClientInfoFlags::DISABLE_CTRL_ALT_DEL
        | ClientInfoFlags::LOGON_NOTIFY
        | ClientInfoFlags::LOGON_ERRORS
        | ClientInfoFlags::VIDEO_DISABLE
        | ClientInfoFlags::ENABLE_WINDOWS_KEY
        | ClientInfoFlags::MAXIMIZE_SHELL;

    if config.autologon {
        flags |= ClientInfoFlags::AUTOLOGON;
    }

    if let crate::Credentials::SmartCard { .. } = &config.credentials {
        flags |= ClientInfoFlags::PASSWORD_IS_SC_PIN;
    }

    if !config.enable_audio_playback {
        flags |= ClientInfoFlags::NO_AUDIO_PLAYBACK;
    }

    if config.enable_audio_capture {
        flags |= ClientInfoFlags::AUDIO_CAPTURE;
    }

    if config.remote_application_mode {
        flags |= ClientInfoFlags::RAIL;
    }

    // Advertise bulk compression support if configured
    let compression_type = if let Some(ct) = config.compression_type {
        flags |= ClientInfoFlags::COMPRESSION;
        info!(compression_type = ?ct, "Advertising bulk compression in Client Info PDU");
        ct
    } else {
        CompressionType::K8 // ignored if ClientInfoFlags::COMPRESSION is not set
    };

    // MS-RDPERP requires RemoteApp launch data on the RAIL channel.
    let (alternate_shell, work_dir) = if config.remote_application_mode {
        (String::new(), String::new())
    } else {
        (config.alternate_shell.clone(), config.work_dir.clone())
    };

    let client_info = ClientInfo {
        credentials: Credentials {
            username: config.credentials.username().unwrap_or("").to_owned(),
            password: config.credentials.secret().to_owned(),
            domain: config.domain.clone(),
        },
        code_page: 0, // ignored if the keyboardLayout field of the Client Core Data is set to zero
        flags,
        compression_type,
        alternate_shell,
        work_dir,
        extra_info: ExtendedClientInfo {
            address_family: match client_addr {
                SocketAddr::V4(_) => AddressFamily::INET,
                SocketAddr::V6(_) => AddressFamily::INET_6,
            },
            address: client_addr.ip().to_string(),
            dir: config.client_dir.clone(),
            optional_data: {
                let builder = ExtendedClientOptionalInfo::builder()
                    .timezone(config.timezone_info.clone())
                    .session_id(0)
                    .performance_flags(config.performance_flags);

                // Resuming a session: prove we held the cookie the server issued
                // for it ([MS-RDPBCGR] 2.2.4.3, derived per 5.5). Absent on a
                // fresh connection, which is an ordinary logon.
                match auto_reconnect_cookie {
                    Some(cookie) => builder
                        .reconnect_cookie(ClientAutoReconnect::from_server_cookie(cookie).to_bytes())
                        .build(),
                    None => builder.build(),
                }
            },
        },
    };

    ClientInfoPdu {
        security_header,
        client_info,
    }
}

#[cfg(test)]
mod tests {
    use ironrdp_pdu::rdp::capability_sets::{MajorPlatformType, RailSupportLevel};
    use ironrdp_pdu::rdp::client_info::ClientInfoFlags;
    use ironrdp_pdu::{gcc, nego, rdp};

    use ironrdp_core::WriteBuf;

    use super::{
        ClientConnector, ClientConnectorState, MULTITRANSPORT_SKIP_WARN_THRESHOLD, create_client_info_pdu,
        create_gcc_blocks, is_multitransport_request,
    };
    use crate::{Config, Credentials, DesktopSize, Sequence as _, State as _, Written};

    #[test]
    fn remote_application_client_info_uses_rail_launch_data() {
        let config = Config {
            desktop_size: DesktopSize {
                width: 1024,
                height: 768,
            },
            monitor_layout: None,
            desktop_scale_factor: 0,
            enable_tls: true,
            enable_credssp: false,
            enable_standard_rdp_security: false,
            legacy_security: None,
            credentials: Credentials::UsernamePassword {
                username: "test".into(),
                password: "test".into(),
            },
            domain: None,
            client_build: 0,
            client_name: "test".into(),
            keyboard_type: gcc::KeyboardType::IBM_ENHANCED,
            keyboard_subtype: 0,
            keyboard_functional_keys_count: 12,
            keyboard_layout: 0,
            connection_type: gcc::ConnectionType::Lan,
            ime_file_name: String::new(),
            bitmap: None,
            dig_product_id: String::new(),
            client_dir: String::new(),
            alternate_shell: "app.exe".into(),
            work_dir: "C:\\apps".into(),
            remote_application_mode: true,
            rail_support_level: RailSupportLevel::SUPPORTED,
            platform: MajorPlatformType::UNIX,
            hardware_id: None,
            request_data: None,
            autologon: false,
            enable_audio_playback: false,
            enable_audio_capture: false,
            enable_graphics_pipeline: false,
            performance_flags: Default::default(),
            license_cache: None,
            timezone_info: Default::default(),
            compression_type: None,
            enable_server_pointer: false,
            pointer_software_rendering: false,
            multitransport_flags: None,
        };

        let client_info = create_client_info_pdu(&config, &"127.0.0.1:3389".parse().unwrap(), None).client_info;

        assert!(client_info.flags.contains(ClientInfoFlags::RAIL));
        assert!(client_info.alternate_shell.is_empty());
        assert!(client_info.work_dir.is_empty());
        assert!(!client_info.flags.contains(ClientInfoFlags::AUDIO_CAPTURE));
    }

    #[test]
    fn audio_capture_flag_is_set_when_enabled() {
        let mut config = Config {
            desktop_size: DesktopSize {
                width: 1024,
                height: 768,
            },
            monitor_layout: None,
            desktop_scale_factor: 0,
            enable_tls: true,
            enable_credssp: false,
            enable_standard_rdp_security: false,
            legacy_security: None,
            credentials: Credentials::UsernamePassword {
                username: "test".into(),
                password: "test".into(),
            },
            domain: None,
            client_build: 0,
            client_name: "test".into(),
            keyboard_type: gcc::KeyboardType::IBM_ENHANCED,
            keyboard_subtype: 0,
            keyboard_functional_keys_count: 12,
            keyboard_layout: 0,
            connection_type: gcc::ConnectionType::Lan,
            ime_file_name: String::new(),
            bitmap: None,
            dig_product_id: String::new(),
            client_dir: String::new(),
            alternate_shell: String::new(),
            work_dir: String::new(),
            remote_application_mode: false,
            rail_support_level: RailSupportLevel::empty(),
            platform: MajorPlatformType::UNIX,
            hardware_id: None,
            request_data: None,
            autologon: false,
            enable_audio_playback: true,
            enable_audio_capture: true,
            enable_graphics_pipeline: false,
            performance_flags: Default::default(),
            license_cache: None,
            timezone_info: Default::default(),
            compression_type: None,
            enable_server_pointer: false,
            pointer_software_rendering: false,
            multitransport_flags: None,
        };

        let client_info = create_client_info_pdu(&config, &"127.0.0.1:3389".parse().unwrap(), None).client_info;
        assert!(client_info.flags.contains(ClientInfoFlags::AUDIO_CAPTURE));
        assert!(!client_info.flags.contains(ClientInfoFlags::NO_AUDIO_PLAYBACK));

        config.enable_audio_capture = false;
        let client_info = create_client_info_pdu(&config, &"127.0.0.1:3389".parse().unwrap(), None).client_info;
        assert!(!client_info.flags.contains(ClientInfoFlags::AUDIO_CAPTURE));
    }

    #[test]
    fn gcc_blocks_advertise_monitor_layout_when_supported() {
        let mut config = Config {
            desktop_size: DesktopSize {
                width: 1_920,
                height: 1_080,
            },
            monitor_layout: Some(gcc::ClientMonitorData {
                monitors: vec![gcc::Monitor {
                    left: 0,
                    top: 0,
                    right: 1_919,
                    bottom: 1_079,
                    flags: gcc::MonitorFlags::PRIMARY,
                }],
            }),
            desktop_scale_factor: 0,
            enable_tls: true,
            enable_credssp: false,
            enable_standard_rdp_security: false,
            legacy_security: None,
            credentials: Credentials::UsernamePassword {
                username: "test".into(),
                password: "test".into(),
            },
            domain: None,
            client_build: 0,
            client_name: "test".into(),
            keyboard_type: gcc::KeyboardType::IBM_ENHANCED,
            keyboard_subtype: 0,
            keyboard_functional_keys_count: 12,
            keyboard_layout: 0,
            connection_type: gcc::ConnectionType::Lan,
            ime_file_name: String::new(),
            bitmap: None,
            dig_product_id: String::new(),
            client_dir: String::new(),
            alternate_shell: String::new(),
            work_dir: String::new(),
            remote_application_mode: false,
            rail_support_level: RailSupportLevel::empty(),
            platform: MajorPlatformType::UNIX,
            hardware_id: None,
            request_data: None,
            autologon: false,
            enable_audio_playback: false,
            enable_audio_capture: false,
            enable_graphics_pipeline: false,
            performance_flags: Default::default(),
            license_cache: None,
            timezone_info: Default::default(),
            compression_type: None,
            enable_server_pointer: false,
            pointer_software_rendering: false,
            multitransport_flags: None,
        };

        let blocks = create_gcc_blocks(
            &config,
            None,
            nego::SecurityProtocol::empty(),
            true,
            core::iter::empty(),
        )
        .expect("valid GCC Client Monitor Data");

        assert_eq!(blocks.monitor, config.monitor_layout);
        assert!(
            blocks
                .core
                .optional_data
                .early_capability_flags
                .expect("early capability flags are present")
                .contains(gcc::ClientEarlyCapabilityFlags::SUPPORT_MONITOR_LAYOUT_PDU)
        );

        config.monitor_layout = None;
        let blocks = create_gcc_blocks(
            &config,
            None,
            nego::SecurityProtocol::empty(),
            true,
            core::iter::empty(),
        )
        .expect("valid GCC Client Monitor Data");

        assert!(blocks.monitor.is_none());
        assert!(
            blocks
                .core
                .optional_data
                .early_capability_flags
                .expect("early capability flags are present")
                .contains(gcc::ClientEarlyCapabilityFlags::SUPPORT_MONITOR_LAYOUT_PDU)
        );

        let blocks = create_gcc_blocks(
            &config,
            None,
            nego::SecurityProtocol::empty(),
            false,
            core::iter::empty(),
        )
        .expect("valid GCC Client Monitor Data");

        assert!(blocks.monitor.is_none());
        assert!(blocks.message_channel.is_none());
        assert!(blocks.multi_transport_channel.is_none());
        assert!(
            !blocks
                .core
                .optional_data
                .early_capability_flags
                .expect("early capability flags are present")
                .contains(gcc::ClientEarlyCapabilityFlags::SUPPORT_MONITOR_LAYOUT_PDU)
        );

        let cluster_data = gcc::ClientClusterData {
            flags: gcc::RedirectionFlags::REDIRECTION_SUPPORTED | gcc::RedirectionFlags::REDIRECTED_SESSION_FIELD_VALID,
            redirection_version: gcc::RedirectionVersion::V6,
            redirected_session_id: 0,
        };
        let blocks = create_gcc_blocks(
            &config,
            Some(&cluster_data),
            nego::SecurityProtocol::empty(),
            true,
            core::iter::empty(),
        )
        .expect("valid GCC Client Cluster Data");
        assert_eq!(blocks.cluster, Some(cluster_data));
    }

    #[derive(Debug)]
    struct TrivialStaticChannel;

    ironrdp_svc::impl_as_any!(TrivialStaticChannel);

    impl ironrdp_svc::SvcProcessor for TrivialStaticChannel {
        fn channel_name(&self) -> gcc::ChannelName {
            gcc::ChannelName::from_utf8("trivial").expect("valid static channel name")
        }

        fn process(&mut self, _payload: &[u8]) -> ironrdp_pdu::PduResult<Vec<ironrdp_svc::SvcMessage>> {
            Ok(Vec::new())
        }
    }

    impl ironrdp_svc::SvcClientProcessor for TrivialStaticChannel {}

    #[test]
    fn advertised_static_channels_are_marked_initialized() {
        let config = test_config(false);

        let static_channel = ironrdp_svc::StaticVirtualChannel::new(TrivialStaticChannel);
        let blocks = create_gcc_blocks(
            &config,
            None,
            nego::SecurityProtocol::empty(),
            true,
            core::iter::once(&static_channel),
        )
        .expect("valid GCC Client Network Data");

        let network = blocks.network.expect("static channel advertised");
        assert_eq!(network.channels.len(), 1);
        assert!(
            network.channels[0]
                .options
                .contains(gcc::ChannelOptions::INITIALIZED | gcc::ChannelOptions::ENCRYPT_RDP)
        );
    }

    fn test_config(enable_graphics_pipeline: bool) -> Config {
        Config {
            desktop_size: DesktopSize {
                width: 1024,
                height: 768,
            },
            monitor_layout: None,
            desktop_scale_factor: 0,
            enable_tls: true,
            enable_credssp: false,
            enable_standard_rdp_security: false,
            legacy_security: None,
            credentials: Credentials::UsernamePassword {
                username: "test".into(),
                password: "test".into(),
            },
            domain: None,
            client_build: 0,
            client_name: "test".into(),
            keyboard_type: gcc::KeyboardType::IBM_ENHANCED,
            keyboard_subtype: 0,
            keyboard_functional_keys_count: 12,
            keyboard_layout: 0,
            connection_type: gcc::ConnectionType::Lan,
            ime_file_name: String::new(),
            bitmap: None,
            dig_product_id: String::new(),
            client_dir: String::new(),
            alternate_shell: String::new(),
            work_dir: String::new(),
            remote_application_mode: false,
            rail_support_level: RailSupportLevel::empty(),
            platform: MajorPlatformType::UNIX,
            hardware_id: None,
            request_data: None,
            autologon: false,
            enable_audio_playback: false,
            enable_audio_capture: false,
            enable_graphics_pipeline,
            performance_flags: Default::default(),
            license_cache: None,
            timezone_info: Default::default(),
            compression_type: None,
            enable_server_pointer: false,
            pointer_software_rendering: false,
            multitransport_flags: None,
        }
    }

    #[test]
    fn graphics_pipeline_early_capability_follows_config() {
        let config = test_config(true);
        let blocks = create_gcc_blocks(
            &config,
            None,
            nego::SecurityProtocol::HYBRID_EX,
            false,
            core::iter::empty(),
        )
        .expect("valid GCC blocks");
        let early_capability_flags = blocks
            .core
            .optional_data
            .early_capability_flags
            .expect("early caps are always written");
        assert!(early_capability_flags.contains(gcc::ClientEarlyCapabilityFlags::SUPPORT_DYN_VC_GFX_PROTOCOL));
        assert!(early_capability_flags.contains(gcc::ClientEarlyCapabilityFlags::SUPPORT_NET_CHAR_AUTODETECT));

        let config = test_config(false);
        let blocks = create_gcc_blocks(
            &config,
            None,
            nego::SecurityProtocol::HYBRID_EX,
            false,
            core::iter::empty(),
        )
        .expect("valid GCC blocks");
        let early_capability_flags = blocks
            .core
            .optional_data
            .early_capability_flags
            .expect("early caps are always written");
        assert!(!early_capability_flags.contains(gcc::ClientEarlyCapabilityFlags::SUPPORT_DYN_VC_GFX_PROTOCOL));
    }

    #[test]
    fn device_scale_factor_follows_desktop_scale_factor() {
        for (desktop_scale_factor, expected) in [
            (100, 100),
            (125, 100),
            (150, 140),
            (175, 140),
            (200, 180),
            (500, 180),
            (0, 0),
            (501, 0),
        ] {
            let mut config = test_config(false);
            config.desktop_scale_factor = desktop_scale_factor;
            let blocks = create_gcc_blocks(
                &config,
                None,
                nego::SecurityProtocol::HYBRID_EX,
                false,
                core::iter::empty(),
            )
            .expect("valid GCC blocks");
            assert_eq!(
                blocks.core.optional_data.device_scale_factor,
                Some(expected),
                "desktop scale factor {desktop_scale_factor}"
            );
            assert_eq!(
                blocks.core.optional_data.desktop_scale_factor,
                Some(desktop_scale_factor)
            );
        }
    }

    /// The exact bytes captured from the failing connection (see
    /// `rdp/ironrdp-fork.md` in the Tessera repository): an Auto-Detect
    /// Request whose `BasicSecurityHeader.flags` are `0x1000`
    /// (SEC_AUTODETECT_REQ). It is not a multitransport request at all, but it
    /// arrives on the MCS message channel, which is where multitransport
    /// requests also arrive.
    const CAPTURED_AUTODETECT_PROBE: [u8; 10] = [0, 16, 0, 0, 6, 0, 0, 0, 20, 0];

    const TEST_IO_CHANNEL_ID: u16 = 1003;
    const TEST_MESSAGE_CHANNEL_ID: u16 = 1004;
    const TEST_USER_CHANNEL_ID: u16 = 1007;

    fn minimal_config() -> Config {
        Config {
            desktop_size: DesktopSize {
                width: 1024,
                height: 768,
            },
            monitor_layout: None,
            desktop_scale_factor: 0,
            enable_tls: true,
            enable_credssp: false,
            enable_standard_rdp_security: false,
            legacy_security: None,
            credentials: Credentials::UsernamePassword {
                username: "test".into(),
                password: "test".into(),
            },
            domain: None,
            client_build: 0,
            client_name: "test".into(),
            keyboard_type: gcc::KeyboardType::IBM_ENHANCED,
            keyboard_subtype: 0,
            keyboard_functional_keys_count: 12,
            keyboard_layout: 0,
            connection_type: gcc::ConnectionType::Lan,
            ime_file_name: String::new(),
            bitmap: None,
            dig_product_id: String::new(),
            client_dir: String::new(),
            alternate_shell: String::new(),
            work_dir: String::new(),
            remote_application_mode: false,
            rail_support_level: RailSupportLevel::SUPPORTED,
            platform: MajorPlatformType::UNIX,
            hardware_id: None,
            request_data: None,
            autologon: false,
            enable_audio_playback: false,
            enable_audio_capture: false,
            enable_graphics_pipeline: false,
            performance_flags: Default::default(),
            license_cache: None,
            timezone_info: Default::default(),
            compression_type: None,
            enable_server_pointer: false,
            pointer_software_rendering: false,
            multitransport_flags: None,
        }
    }

    /// A connector parked in [`ClientConnectorState::MultitransportBootstrapping`],
    /// which is where the connector sits between a finished licensing exchange
    /// and the Demand Active.
    fn connector_in_multitransport_bootstrapping() -> ClientConnector {
        let mut connector = ClientConnector::new(minimal_config(), "127.0.0.1:3389".parse().unwrap());
        connector.message_channel_id = Some(TEST_MESSAGE_CHANNEL_ID);
        connector.state = ClientConnectorState::MultitransportBootstrapping {
            io_channel_id: TEST_IO_CHANNEL_ID,
            user_channel_id: TEST_USER_CHANNEL_ID,
            message_channel_id: Some(TEST_MESSAGE_CHANNEL_ID),
            requests_seen: 0,
        };
        connector
    }

    /// Builds a Send Data Indication PDU carrying `user_data` verbatim,
    /// matching the wire shape `ironrdp_pdu::mcs::decode_send_data_indication`
    /// expects — i.e. what a server actually sends.
    ///
    /// `initiator_id` is PER-encoded relative to MCS's BASE_CHANNEL_ID (1001);
    /// anything lower underflows the encoder.
    fn encode_send_data_indication(initiator_id: u16, channel_id: u16, user_data: &[u8]) -> Vec<u8> {
        let pdu = ironrdp_pdu::mcs::SendDataIndication {
            initiator_id,
            channel_id,
            user_data: std::borrow::Cow::Borrowed(user_data),
        };
        let mut buf = WriteBuf::new();
        ironrdp_core::encode_buf(&ironrdp_pdu::x224::X224(pdu), &mut buf)
            .expect("encoding a Send Data Indication for the test fixture must not fail");
        buf.into_inner()
    }

    #[test]
    fn captured_autodetect_probe_is_not_a_multitransport_request() {
        assert!(!is_multitransport_request(&CAPTURED_AUTODETECT_PROBE));
    }

    #[test]
    fn sec_transport_req_alone_is_a_multitransport_request() {
        // flags = 0x0002, little-endian.
        assert!(is_multitransport_request(&[0x02, 0x00]));
    }

    /// [MS-RDPBCGR] 2.2.8.1.1.2.1 says SEC_RESET_SEQNO (0x0010) and
    /// SEC_IGNORE_SEQNO (0x0020) MUST be ignored, so their presence must not
    /// turn a request into something to skip.
    #[test]
    fn sec_transport_req_with_ignorable_seqno_flags_is_a_multitransport_request() {
        // flags = 0x0032, little-endian.
        assert!(is_multitransport_request(&[0x32, 0x00]));
    }

    /// The response flag is the client -> server direction; seeing it inbound is
    /// not a request, and a `contains`-style check would have accepted it.
    #[test]
    fn sec_transport_rsp_is_not_a_multitransport_request() {
        // flags = 0x0004, little-endian.
        assert!(!is_multitransport_request(&[0x04, 0x00]));
    }

    #[test]
    fn short_payloads_are_rejected_without_panicking() {
        assert!(!is_multitransport_request(&[]));
        assert!(!is_multitransport_request(&[0x02]));
    }

    /// A Windows RDS host interleaves auto-detect probes into every phase of
    /// the connection sequence, multitransport bootstrapping included. They
    /// arrive on the message channel, which is also where Initiate
    /// Multitransport Requests arrive, so channel routing alone does not tell
    /// them apart — and feeding one to `MultitransportRequestPdu::decode`
    /// killed the whole connection with a bare "decode error".
    ///
    /// Drives the probe through repeatedly: the skip counter must climb and the
    /// state must not move. Like guard 1's twin test this does not observe the
    /// `debug!`/`warn!` escalation itself — no tracing harness is wired into
    /// this crate — but it covers the counting `log_skipped_non_multitransport_pdu`
    /// reads.
    #[test]
    fn autodetect_probe_during_multitransport_bootstrapping_is_skipped_not_fatal() {
        let mut connector = connector_in_multitransport_bootstrapping();
        let probe = encode_send_data_indication(
            TEST_USER_CHANNEL_ID,
            TEST_MESSAGE_CHANNEL_ID,
            &CAPTURED_AUTODETECT_PROBE,
        );
        let mut output = WriteBuf::new();

        for expected_skip_count in 1..=(MULTITRANSPORT_SKIP_WARN_THRESHOLD + 2) {
            let written = connector
                .step(&probe, None, &mut output)
                .expect("an auto-detect probe must not fail multitransport bootstrapping");

            assert!(matches!(written, Written::Nothing));
            assert!(
                matches!(
                    connector.state,
                    ClientConnectorState::MultitransportBootstrapping { requests_seen: 0, .. }
                ),
                "expected to stay in MultitransportBootstrapping with the request count untouched, got {}",
                connector.state.name()
            );
            assert_eq!(connector.multitransport_skip_count, expected_skip_count);
        }
    }

    /// The guard must not swallow the thing the phase exists for: a real
    /// request on the same channel still suspends the connector for the caller.
    #[test]
    fn a_real_multitransport_request_still_suspends_the_connector() {
        let mut connector = connector_in_multitransport_bootstrapping();
        let request = rdp::multitransport::MultitransportRequestPdu {
            security_header: rdp::headers::BasicSecurityHeader {
                flags: rdp::headers::BasicSecurityHeaderFlags::TRANSPORT_REQ,
            },
            request_id: 7,
            requested_protocol: rdp::multitransport::RequestedProtocol::UdpFecR,
            security_cookie: [0; 16],
        };
        let user_data = ironrdp_core::encode_vec(&request).expect("encoding the request fixture must not fail");
        let pdu = encode_send_data_indication(TEST_USER_CHANNEL_ID, TEST_MESSAGE_CHANNEL_ID, &user_data);
        let mut output = WriteBuf::new();

        connector
            .step(&pdu, None, &mut output)
            .expect("a well-formed multitransport request must be accepted");

        assert!(
            matches!(
                connector.state,
                ClientConnectorState::MultitransportPending { requests_seen: 1, .. }
            ),
            "expected MultitransportPending after a real request, got {}",
            connector.state.name()
        );
        assert_eq!(connector.multitransport_skip_count, 0);
    }

    /// The phase has no end marker of its own: it ends when the Demand Active
    /// arrives on the I/O channel. Skipping message-channel probes must leave
    /// that exit intact.
    #[test]
    fn a_pdu_on_the_io_channel_still_ends_the_phase_after_skips() {
        let mut connector = connector_in_multitransport_bootstrapping();
        let probe = encode_send_data_indication(
            TEST_USER_CHANNEL_ID,
            TEST_MESSAGE_CHANNEL_ID,
            &CAPTURED_AUTODETECT_PROBE,
        );
        let mut output = WriteBuf::new();

        connector.step(&probe, None, &mut output).expect("probe is skipped");

        // Not a valid Demand Active — reaching the capabilities-exchange decoder
        // at all is the point, and that decoder rejecting these bytes proves the
        // PDU left multitransport bootstrapping rather than being skipped again.
        let io_pdu = encode_send_data_indication(TEST_USER_CHANNEL_ID, TEST_IO_CHANNEL_ID, &[0u8; 8]);
        let _ = connector.step(&io_pdu, None, &mut output);

        assert!(
            !matches!(
                connector.state,
                ClientConnectorState::MultitransportBootstrapping { .. }
            ),
            "an I/O-channel PDU must end the phase, but the connector stayed in {}",
            connector.state.name()
        );
    }

    mod security_exchange {
        use ironrdp_core::{WriteBuf, decode, encode_vec};
        use ironrdp_pdu::gcc::{EncryptionLevel, EncryptionMethod};
        use ironrdp_pdu::rdp::headers::BasicSecurityHeaderFlags;
        use ironrdp_pdu::rdp::server_license::ServerCertificate;
        use ironrdp_pdu::rdp::server_license::cert::{CertificateType, ProprietaryCertificate, RsaPublicKey};
        use ironrdp_pdu::x224::X224;
        use ironrdp_pdu::{gcc, mcs, nego};

        use super::super::{ClientConnector, create_gcc_blocks};
        use crate::legacy_security::LegacySecurityHandle;
        use crate::{Config, Sequence as _, State as _, encode_x224_packet};

        // MS-RDPBCGR 4.1.4: server random and 512-bit proprietary-certificate modulus.
        const SERVER_RANDOM: &str = "1011772030610a12e434a11ef2c39f317da45f01893496e0ff1108697f1ac3d2";
        const SERVER_MODULUS_BE: &str = "bc125626638883d1f6c11fa6551fb1a031fd01a2e57968ea7532ffe8ae552d3cc89bfbc4960270f83d0c5ff1cba5f1d69471f8872e5fd50555c3616dbafe81cb";

        const IO_CHANNEL_ID: u16 = 1003;
        const USER_CHANNEL_ID: u16 = 1007;
        const MESSAGE_CHANNEL_ID: u16 = 1004;

        fn unhex(s: &str) -> Vec<u8> {
            s.as_bytes()
                .chunks(2)
                .map(|pair| u8::from_str_radix(core::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect()
        }

        fn server_cert() -> Vec<u8> {
            let mut modulus: Vec<u8> = unhex(SERVER_MODULUS_BE).into_iter().rev().collect();
            modulus.extend([0; 8]);

            encode_vec(&ServerCertificate {
                issued_permanently: false,
                certificate: CertificateType::Proprietary(ProprietaryCertificate {
                    public_key: RsaPublicKey {
                        public_exponent: 65537,
                        modulus,
                    },
                    signature: vec![0; 72],
                }),
            })
            .unwrap()
        }

        fn server_security(level: EncryptionLevel, method: EncryptionMethod) -> gcc::ServerSecurityData {
            gcc::ServerSecurityData {
                encryption_method: method,
                encryption_level: level,
                server_random: Some(unhex(SERVER_RANDOM).try_into().unwrap()),
                server_cert: server_cert(),
            }
        }

        fn legacy_config(handle: Option<LegacySecurityHandle>) -> Config {
            let mut config = super::minimal_config();
            config.enable_tls = false;
            config.enable_standard_rdp_security = true;
            config.legacy_security = handle;
            config
        }

        fn connector_waiting_for_server_gcc(config: Config) -> ClientConnector {
            let blocks = create_gcc_blocks(
                &config,
                None,
                nego::SecurityProtocol::empty(),
                true,
                core::iter::empty(),
            )
            .expect("valid GCC blocks");
            let connect_initial = mcs::ConnectInitial::with_gcc_blocks(blocks).unwrap();

            let mut connector = ClientConnector::new(config, "127.0.0.1:3389".parse().unwrap());
            connector.state = super::super::ClientConnectorState::BasicSettingsExchangeWaitResponse { connect_initial };
            connector
        }

        fn connect_response(security: gcc::ServerSecurityData) -> Vec<u8> {
            let blocks = gcc::ServerGccBlocks {
                core: gcc::ServerCoreData {
                    version: gcc::RdpVersion::V5_PLUS,
                    optional_data: gcc::ServerCoreOptionalData {
                        client_requested_protocols: Some(nego::SecurityProtocol::empty()),
                        early_capability_flags: Some(gcc::ServerEarlyCapabilityFlags::SKIP_CHANNELJOIN_SUPPORTED),
                    },
                },
                network: gcc::ServerNetworkData {
                    channel_ids: Vec::new(),
                    io_channel: IO_CHANNEL_ID,
                },
                security,
                message_channel: Some(gcc::ServerMessageChannelData {
                    mcs_message_channel_id: MESSAGE_CHANNEL_ID,
                }),
                multi_transport_channel: None,
            };
            let response = mcs::ConnectResponse {
                conference_create_response: gcc::ConferenceCreateResponse::new(USER_CHANNEL_ID, blocks).unwrap(),
                called_connect_id: 1,
                domain_parameters: mcs::DomainParameters::target(),
            };
            let mut buf = WriteBuf::new();
            encode_x224_packet(&response, &mut buf).unwrap();
            buf.into_inner()
        }

        /// Steps the connector through the server's GCC response and the (skipped-join) channel
        /// connection, leaving it on the first state after the channel connection.
        fn run_to_end_of_channel_connection(connector: &mut ClientConnector, security: gcc::ServerSecurityData) {
            let mut output = WriteBuf::new();
            connector
                .step(&connect_response(security), None, &mut output)
                .expect("server GCC response is accepted");
            assert_eq!(connector.state.name(), "ChannelConnection");

            connector.step(&[], None, &mut output).expect("erect domain");
            connector.step(&[], None, &mut output).expect("attach user");
            let confirm = encode_vec(&X224(mcs::AttachUserConfirm {
                result: 0,
                initiator_id: USER_CHANNEL_ID,
            }))
            .unwrap();
            connector
                .step(&confirm, None, &mut output)
                .expect("attach user confirm");
        }

        #[test]
        fn rc4_server_leads_to_security_exchange_and_arms_handle() {
            let handle = LegacySecurityHandle::default();
            let mut connector = connector_waiting_for_server_gcc(legacy_config(Some(handle.clone())));

            run_to_end_of_channel_connection(
                &mut connector,
                server_security(EncryptionLevel::High, EncryptionMethod::BIT_128),
            );
            assert_eq!(connector.state.name(), "SecurityExchange");
            assert!(!handle.is_armed());

            let mut output = WriteBuf::new();
            connector.step(&[], None, &mut output).expect("security exchange");

            assert_eq!(connector.state.name(), "SecureSettingsExchange");
            assert!(handle.is_armed());
            assert_eq!(
                connector.legacy_server_certificate,
                Some(decode::<ServerCertificate>(&server_cert()).unwrap()),
                "GCC certificate is kept for the license exchange"
            );

            let request = decode::<X224<mcs::SendDataRequest<'_>>>(output.filled()).unwrap().0;
            assert_eq!(request.initiator_id, USER_CHANNEL_ID);
            assert_eq!(request.channel_id, IO_CHANNEL_ID);
            // Basic security header (4) + length (4) + 64-byte modulus-sized random + 8 zero padding.
            assert_eq!(request.user_data.len(), 80);
            let flags = u16::from_le_bytes([request.user_data[0], request.user_data[1]]);
            assert_eq!(flags, BasicSecurityHeaderFlags::EXCHANGE_PKT.bits());
            assert_eq!(
                u32::from_le_bytes(request.user_data[4..8].try_into().unwrap()),
                72,
                "length field covers the encrypted random plus padding"
            );
            assert_eq!(&request.user_data[72..80], &[0; 8]);
        }

        #[test]
        fn gcc_certificate_reaches_license_exchange_with_empty_license_certificate() {
            use ironrdp_pdu::rdp::headers::BasicSecurityHeader;
            use ironrdp_pdu::rdp::server_license::{
                LicenseHeader, LicensePdu, PreambleFlags, PreambleType, PreambleVersion, ProductInfo, Scope,
                ServerLicenseRequest,
            };

            let mut connector = ClientConnector::new(super::minimal_config(), "127.0.0.1:3389".parse().unwrap());
            connector.legacy_server_certificate = Some(decode::<ServerCertificate>(&server_cert()).unwrap());
            connector.state = super::super::ClientConnectorState::ConnectTimeAutoDetection {
                io_channel_id: IO_CHANNEL_ID,
                user_channel_id: USER_CHANNEL_ID,
            };
            let mut output = WriteBuf::new();
            connector.step(&[], None, &mut output).expect("advance to licensing");
            assert_eq!(connector.state.name(), "LicensingExchange");

            let mut request = ServerLicenseRequest {
                license_header: LicenseHeader {
                    security_header: BasicSecurityHeader {
                        flags: BasicSecurityHeaderFlags::LICENSE_PKT,
                    },
                    preamble_message_type: PreambleType::LicenseRequest,
                    preamble_flags: PreambleFlags::empty(),
                    preamble_version: PreambleVersion::V3,
                    preamble_message_size: 0,
                },
                server_random: vec![7; 32],
                product_info: ProductInfo {
                    version: 0x60000,
                    company_name: "Microsoft Corporation".to_owned(),
                    product_id: "A02".to_owned(),
                },
                server_certificate: None,
                scope_list: vec![Scope("microsoft.com".to_owned())],
            };
            request.license_header.preamble_message_size = u16::try_from(request.size()).unwrap();
            let user_data = encode_vec(&LicensePdu::from(request)).unwrap();
            let input = super::encode_send_data_indication(USER_CHANNEL_ID, IO_CHANNEL_ID, &user_data);

            let mut output = WriteBuf::new();
            let written = connector
                .step(&input, None, &mut output)
                .expect("GCC certificate must let the license exchange proceed");

            assert!(matches!(written, crate::Written::Size(_)));
        }

        #[test]
        fn proprietary_certificate_yields_the_big_endian_public_key() {
            let public_key = {
                let cert = decode::<ServerCertificate>(&server_cert()).unwrap();
                super::super::server_public_key(&cert).unwrap()
            };

            let mut expected = vec![0x30, 0x48, 0x02, 0x41, 0x00];
            expected.extend(unhex(SERVER_MODULUS_BE));
            expected.extend([0x02, 0x03, 0x01, 0x00, 0x01]);
            assert_eq!(public_key, expected);
        }

        #[test]
        fn fips_server_is_rejected_with_spec_message() {
            let mut connector = connector_waiting_for_server_gcc(legacy_config(Some(LegacySecurityHandle::default())));
            let mut output = WriteBuf::new();

            let err = connector
                .step(
                    &connect_response(server_security(EncryptionLevel::Fips, EncryptionMethod::FIPS)),
                    None,
                    &mut output,
                )
                .unwrap_err();

            assert!(
                format!("{err:?}").contains("server requires FIPS encryption, which Tessera does not support"),
                "{err:?}"
            );
        }

        #[test]
        fn standard_security_without_handle_offers_no_encryption() {
            let blocks = create_gcc_blocks(
                &legacy_config(None),
                None,
                nego::SecurityProtocol::empty(),
                true,
                core::iter::empty(),
            )
            .expect("valid GCC blocks");

            assert_eq!(blocks.security, gcc::ClientSecurityData::no_security());
        }

        #[test]
        fn fips_method_at_a_non_fips_level_is_rejected() {
            let mut connector = connector_waiting_for_server_gcc(legacy_config(Some(LegacySecurityHandle::default())));
            let mut output = WriteBuf::new();

            let err = connector
                .step(
                    &connect_response(server_security(EncryptionLevel::High, EncryptionMethod::FIPS)),
                    None,
                    &mut output,
                )
                .unwrap_err();

            assert!(format!("{err:?}").contains("which Tessera does not support"), "{err:?}");
        }

        #[test]
        fn rc4_without_handle_is_an_error() {
            let mut connector = connector_waiting_for_server_gcc(legacy_config(Some(LegacySecurityHandle::default())));
            connector.config.legacy_security = None;
            let mut output = WriteBuf::new();

            let err = connector
                .step(
                    &connect_response(server_security(EncryptionLevel::High, EncryptionMethod::BIT_128)),
                    None,
                    &mut output,
                )
                .unwrap_err();

            assert!(format!("{err:?}").contains("legacy security handle missing"), "{err:?}");
        }

        #[test]
        fn encryption_level_none_without_handle_keeps_existing_path() {
            let mut connector = connector_waiting_for_server_gcc(legacy_config(None));

            run_to_end_of_channel_connection(&mut connector, gcc::ServerSecurityData::no_security());

            assert_eq!(connector.state.name(), "SecureSettingsExchange");
        }

        #[test]
        fn encryption_level_none_with_handle_is_rejected() {
            let handle = LegacySecurityHandle::default();
            let mut connector = connector_waiting_for_server_gcc(legacy_config(Some(handle.clone())));
            let mut output = WriteBuf::new();

            let err = connector
                .step(
                    &connect_response(gcc::ServerSecurityData::no_security()),
                    None,
                    &mut output,
                )
                .unwrap_err();

            assert!(
                format!("{err:?}").contains("server selected no encryption for legacy RDP security"),
                "{err:?}"
            );
            assert!(!handle.is_armed());
        }
    }
}
