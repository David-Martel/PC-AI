// Network Level Authentication (CredSSP) probe for Windows Remote Desktop hosts.
//
// It runs the RDP connection sequence only as far as the server's answer to the client's NTLM AUTHENTICATE message
// (MS-RDPBCGR 1.3.1.1 steps 1-2, MS-CSSP 3.1.5 steps 1-3), verifies the server's public-key binding, and then closes
// the socket. It never sends TSCredentials (authInfo), so the host performs only a network logon and creates no
// session: an existing session of the same user is not taken over or disconnected. FreeRDP's +auth-only does not stop
// there; at 3.33.1 it completes the connection sequence up to activation before disconnecting.
//
// Loaded by MachineCredentials.psm1 (Test-MachineRdpNla) with Add-Type. Needs .NET 7 or later (NegotiateAuthentication,
// System.Formats.Asn1), so PowerShell 7. Tests: Tests/Unit/MachineRdpTooling.Tests.ps1. Runbook: docs/windows-fleet-rdp.md.
using System;
using System.Buffers;
using System.Formats.Asn1;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Security;
using System.Net.Sockets;
using System.Numerics;
using System.Security;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Threading;

namespace PcaiMachine
{
    public sealed class RdpNlaResult
    {
        // Last stage reached: Connect, Negotiate, Tls, CredSsp, Done.
        public string Stage = "Connect";
        // Accepted: the server accepted the credential and proved it holds the matching key.
        // Rejected: the server refused the credential: an errorCode it sent or, from a CredSSP v2 server only, a clean
        //   close (zero bytes) where its answer to AUTHENTICATE should start. Timeouts, resets and partial frames are Error.
        // Refused: the server would not start NLA (or Restricted Admin) at negotiation; no credential was sent.
        // Unreachable: no TCP connection. Error: anything else (Detail says what).
        public string Outcome = "Error";
        public uint SelectedProtocol;
        public byte ResponseFlags;
        public bool RestrictedAdminSupported;
        public uint NegotiationFailureCode;
        public string CertSha256;
        public int ServerCredSspVersion;
        public uint? ServerErrorCode;
        public string Detail = "";
    }

    public sealed class TsRequest
    {
        public int Version;
        public byte[] NegoToken;
        public byte[] PubKeyAuth;
        public uint? ErrorCode;
        public byte[] ClientNonce;
    }

    // The peer closed the connection cleanly where the next frame should have started: a read returned 0 bytes before
    // any byte of the frame arrived. A close in the middle of a frame is a plain EndOfStreamException.
    public sealed class ConnectionClosedException : EndOfStreamException
    {
        public ConnectionClosedException() : base("The server closed the connection.") { }
    }

    public static class RdpNla
    {
        public const uint ProtocolSsl = 0x1;
        public const uint ProtocolHybrid = 0x2;
        public const byte RestrictedAdminModeRequired = 0x01;
        public const byte RestrictedAdminModeSupported = 0x08;
        public const int CredSspVersion = 6;
        const string ClientServerMagic = "CredSSP Client-To-Server Binding Hash\0";
        const string ServerClientMagic = "CredSSP Server-To-Client Binding Hash\0";

        // TPKT + X.224 Connection Request + RDP_NEG_REQ (MS-RDPBCGR 2.2.1.1). No routing token or cookie.
        public static byte[] BuildConnectionRequest(uint requestedProtocols, byte flags)
        {
            var pdu = new byte[19];
            pdu[0] = 3; pdu[3] = 19;            // TPKT version 3, length 19 (big endian)
            pdu[4] = 14; pdu[5] = 0xE0;         // X.224 length indicator, CR TPDU; DST-REF, SRC-REF, class stay 0
            pdu[11] = 0x01; pdu[12] = flags;    // TYPE_RDP_NEG_REQ, flags
            pdu[13] = 8;                        // length 8 (little endian)
            BitConverter.GetBytes(requestedProtocols).CopyTo(pdu, 15);
            if (!BitConverter.IsLittleEndian) Array.Reverse(pdu, 15, 4);
            return pdu;
        }

        // Parses TPKT + X.224 Connection Confirm + RDP_NEG_RSP / RDP_NEG_FAILURE into the result. Returns false when the
        // server will not continue to TLS + CredSSP.
        public static bool ParseConnectionConfirm(byte[] pdu, RdpNlaResult result)
        {
            if (pdu == null || pdu.Length < 11 || pdu[0] != 3)
            {
                result.Outcome = "Error"; result.Detail = "The reply is not a TPKT packet."; return false;
            }
            if ((pdu[5] & 0xF0) != 0xD0)
            {
                result.Outcome = "Error"; result.Detail = "The reply is not an X.224 Connection Confirm."; return false;
            }
            if (pdu[4] < 14 || pdu.Length < 19)
            {
                result.Outcome = "Refused"; result.Detail = "The server answered without negotiation data (standard RDP security only)."; return false;
            }
            uint value = (uint)(pdu[15] | pdu[16] << 8 | pdu[17] << 16 | pdu[18] << 24);
            switch (pdu[11])
            {
                case 0x02:
                    result.ResponseFlags = pdu[12];
                    result.SelectedProtocol = value;
                    result.RestrictedAdminSupported = (pdu[12] & RestrictedAdminModeSupported) != 0;
                    return true;
                case 0x03:
                    result.NegotiationFailureCode = value;
                    result.Outcome = "Refused";
                    result.Detail = "The server sent RDP_NEG_FAILURE " + NegotiationFailureName(value) + ".";
                    return false;
                default:
                    result.Outcome = "Error"; result.Detail = "Unknown negotiation type 0x" + pdu[11].ToString("X2") + "."; return false;
            }
        }

        public static string NegotiationFailureName(uint code)
        {
            switch (code)
            {
                case 1: return "SSL_REQUIRED_BY_SERVER";
                case 2: return "SSL_NOT_ALLOWED_BY_SERVER";
                case 3: return "SSL_CERT_NOT_ON_SERVER";
                case 4: return "INCONSISTENT_FLAGS";
                case 5: return "HYBRID_REQUIRED_BY_SERVER";
                case 6: return "SSL_WITH_USER_AUTH_REQUIRED_BY_SERVER";
                default: return "0x" + code.ToString("X8");
            }
        }

        static Asn1Tag Ctx(int n) { return new Asn1Tag(TagClass.ContextSpecific, n, true); }

        // TSRequest (MS-CSSP 2.2.1). Every field is an explicit context tag.
        public static byte[] EncodeTsRequest(int version, byte[] negoToken, byte[] pubKeyAuth, byte[] clientNonce)
        {
            var w = new AsnWriter(AsnEncodingRules.DER);
            w.PushSequence();
            w.PushSequence(Ctx(0)); w.WriteInteger(version); w.PopSequence(Ctx(0));
            if (negoToken != null)
            {
                w.PushSequence(Ctx(1));
                w.PushSequence();                       // NegoData: SEQUENCE OF
                w.PushSequence();                       //   SEQUENCE {
                w.PushSequence(Ctx(0)); w.WriteOctetString(negoToken); w.PopSequence(Ctx(0));
                w.PopSequence();
                w.PopSequence();
                w.PopSequence(Ctx(1));
            }
            if (pubKeyAuth != null) { w.PushSequence(Ctx(3)); w.WriteOctetString(pubKeyAuth); w.PopSequence(Ctx(3)); }
            if (clientNonce != null) { w.PushSequence(Ctx(5)); w.WriteOctetString(clientNonce); w.PopSequence(Ctx(5)); }
            w.PopSequence();
            return w.Encode();
        }

        public static TsRequest DecodeTsRequest(byte[] der)
        {
            var request = new TsRequest();
            var outer = new AsnReader(der, AsnEncodingRules.DER).ReadSequence();
            while (outer.HasData)
            {
                Asn1Tag tag = outer.PeekTag();
                AsnReader field = outer.ReadSequence(tag);
                switch (tag.TagValue)
                {
                    case 0: request.Version = (int)field.ReadInteger(); break;
                    case 1:
                        AsnReader item = field.ReadSequence().ReadSequence();
                        request.NegoToken = item.ReadSequence(Ctx(0)).ReadOctetString();
                        break;
                    case 3: request.PubKeyAuth = field.ReadOctetString(); break;
                    case 4:
                        // NTSTATUS, signed or unsigned on the wire depending on the encoder.
                        BigInteger code = field.ReadInteger();
                        request.ErrorCode = (uint)(code & uint.MaxValue); // two's complement: a negative value masks to the same NTSTATUS
                        break;
                    case 5: request.ClientNonce = field.ReadOctetString(); break;
                    default: field.ReadEncodedValue(); break;
                }
            }
            return request;
        }

        public static byte[] ClientBindingHash(byte[] nonce, byte[] publicKey) { return BindingHash(ClientServerMagic, nonce, publicKey); }
        public static byte[] ServerBindingHash(byte[] nonce, byte[] publicKey) { return BindingHash(ServerClientMagic, nonce, publicKey); }

        static byte[] BindingHash(string magic, byte[] nonce, byte[] publicKey)
        {
            byte[] m = Encoding.ASCII.GetBytes(magic);
            byte[] data = new byte[m.Length + nonce.Length + publicKey.Length];
            m.CopyTo(data, 0); nonce.CopyTo(data, m.Length); publicKey.CopyTo(data, m.Length + nonce.Length);
            return SHA256.HashData(data);
        }

        public static string StatusName(uint status)
        {
            switch (status)
            {
                case 0xC000006D: return "STATUS_LOGON_FAILURE";
                case 0xC000006A: return "STATUS_WRONG_PASSWORD";
                case 0xC0000064: return "STATUS_NO_SUCH_USER";
                case 0xC0000234: return "STATUS_ACCOUNT_LOCKED_OUT";
                case 0xC0000072: return "STATUS_ACCOUNT_DISABLED";
                case 0xC000006E: return "STATUS_ACCOUNT_RESTRICTION";
                case 0xC000015B: return "STATUS_LOGON_TYPE_NOT_GRANTED";
                case 0xC0000071: return "STATUS_PASSWORD_EXPIRED";
                case 0xC0000224: return "STATUS_PASSWORD_MUST_CHANGE";
                default: return "0x" + status.ToString("X8");
            }
        }

        // NTSTATUS values that mean "the credential was refused", as opposed to a protocol or server error.
        public static bool IsCredentialRefusal(uint status)
        {
            switch (status)
            {
                case 0xC000006D: case 0xC000006A: case 0xC0000064: case 0xC0000234: case 0xC0000072:
                case 0xC000006E: case 0xC000015B: case 0xC0000071: case 0xC0000224:
                    return true;
                default: return false;
            }
        }

        static void ReadExact(Stream s, byte[] buffer, int offset, int count, bool frameStart = false)
        {
            int wanted = count;
            while (count > 0)
            {
                int n = s.Read(buffer, offset, count);
                if (n <= 0)
                {
                    if (frameStart && count == wanted) throw new ConnectionClosedException();
                    throw new EndOfStreamException("The server closed the connection in the middle of a frame.");
                }
                offset += n; count -= n;
            }
        }

        static byte[] ReadTpkt(Stream s)
        {
            var header = new byte[4];
            ReadExact(s, header, 0, 4);
            int length = header[2] << 8 | header[3];
            if (header[0] != 3 || length < 4 || length > 4096) throw new InvalidDataException("Bad TPKT header.");
            var pdu = new byte[length];
            header.CopyTo(pdu, 0);
            ReadExact(s, pdu, 4, length - 4);
            return pdu;
        }

        public static byte[] ReadDer(Stream s)
        {
            var head = new byte[2];
            ReadExact(s, head, 0, 2, true);
            if (head[0] != 0x30) throw new InvalidDataException("The server did not send a TSRequest.");
            int length, lengthBytes = 0;
            if ((head[1] & 0x80) == 0) length = head[1];
            else
            {
                lengthBytes = head[1] & 0x7F;
                if (lengthBytes < 1 || lengthBytes > 3) throw new InvalidDataException("Bad TSRequest length.");
                var lb = new byte[lengthBytes];
                ReadExact(s, lb, 0, lengthBytes);
                length = 0;
                foreach (byte b in lb) length = length << 8 | b;
            }
            if (length > 65536) throw new InvalidDataException("TSRequest too large.");
            var der = new byte[2 + lengthBytes + length];
            head.CopyTo(der, 0);
            if (lengthBytes > 0)
            {
                int v = length;
                for (int i = lengthBytes - 1; i >= 0; i--) { der[2 + i] = (byte)(v & 0xFF); v >>= 8; }
            }
            ReadExact(s, der, 2 + lengthBytes, length);
            return der;
        }

        static void Send(Stream s, byte[] data) { s.Write(data, 0, data.Length); s.Flush(); }

        // Reads the server's answer to NTLM AUTHENTICATE. Returns it, or returns null after setting result.Outcome and
        // Detail when no answer arrived. Only a clean close from a CredSSP v2 server counts as a refusal: v3 and later
        // send an errorCode (MS-CSSP 3.1.5), and a timeout, reset or truncated frame says nothing about the credential.
        // Test-MachineRdpNla sends the real credential only after the wrong-password control is Rejected, so a
        // transport failure must never read as Rejected.
        public static TsRequest ReadAuthenticateAnswer(Stream s, int serverCredSspVersion, RdpNlaResult result)
        {
            try { return DecodeTsRequest(ReadDer(s)); }
            catch (ConnectionClosedException) when (serverCredSspVersion < 3)
            {
                result.Outcome = "Rejected";
                result.Detail = "The CredSSP v" + serverCredSspVersion + " server closed the connection after the NTLM AUTHENTICATE message.";
            }
            catch (ConnectionClosedException)
            {
                result.Outcome = "Error";
                result.Detail = "The CredSSP v" + serverCredSspVersion + " server closed the connection after NTLM AUTHENTICATE without an errorCode; not counted as a rejection.";
            }
            catch (IOException e)
            {
                result.Outcome = "Error";
                result.Detail = "No complete answer to NTLM AUTHENTICATE (" + e.GetType().Name + ": " + e.Message + "); not counted as a rejection.";
            }
            return null;
        }

        public static RdpNlaResult Probe(string host, int port, string userName, string domain, SecureString password,
            bool restrictedAdmin, int timeoutMilliseconds, string expectedCertSha256)
        {
            var result = new RdpNlaResult();
            using (var tcp = new TcpClient())
            {
                try
                {
                    using (var cts = new CancellationTokenSource(timeoutMilliseconds))
                        tcp.ConnectAsync(host, port, cts.Token).AsTask().GetAwaiter().GetResult();
                }
                catch (OperationCanceledException)
                {
                    result.Outcome = "Unreachable"; result.Detail = "TCP " + port + " did not answer in time."; return result;
                }
                catch (Exception)
                {
                    result.Outcome = "Unreachable"; result.Detail = "TCP " + port + " connection failed."; return result;
                }
                tcp.ReceiveTimeout = timeoutMilliseconds;
                tcp.SendTimeout = timeoutMilliseconds;
                NetworkStream network = tcp.GetStream();
                X509Certificate2 serverCert = null;
                try
                {
                    result.Stage = "Negotiate";
                    byte flags = restrictedAdmin ? RestrictedAdminModeRequired : (byte)0;
                    Send(network, BuildConnectionRequest(ProtocolSsl | ProtocolHybrid, flags));
                    if (!ParseConnectionConfirm(ReadTpkt(network), result)) return result;
                    if ((result.SelectedProtocol & ProtocolHybrid) == 0)
                    {
                        result.Outcome = "Refused";
                        result.Detail = "The server selected protocol 0x" + result.SelectedProtocol.ToString("X") + ", not NLA (CredSSP).";
                        return result;
                    }
                    if (restrictedAdmin && !result.RestrictedAdminSupported)
                    {
                        result.Outcome = "Refused";
                        result.Detail = "The server does not advertise Restricted Admin; no credential was sent.";
                        return result;
                    }

                    result.Stage = "Tls";
                    using (var tls = new SslStream(network, false, (sender, cert, chain, errors) =>
                    {
                        // Remote Desktop certificates are self-signed. CredSSP binds the key to the NTLM session below,
                        // and expectedCertSha256 pins it before any credential leaves this host.
                        if (cert != null) { serverCert?.Dispose(); serverCert = new X509Certificate2(cert); }
                        return true;
                    }))
                    {
                        tls.AuthenticateAsClient(host);
                        if (serverCert == null) { result.Outcome = "Error"; result.Detail = "No server certificate."; return result; }
                        result.CertSha256 = Convert.ToHexString(SHA256.HashData(serverCert.RawData));
                        if (!string.IsNullOrEmpty(expectedCertSha256) &&
                            !string.Equals(expectedCertSha256.Replace(":", ""), result.CertSha256, StringComparison.OrdinalIgnoreCase))
                        {
                            result.Outcome = "Error";
                            result.Detail = "The server certificate does not match the pinned SHA-256; no credential was sent.";
                            return result;
                        }
                        byte[] publicKey = serverCert.GetPublicKey();

                        result.Stage = "CredSsp";
                        var options = new NegotiateAuthenticationClientOptions
                        {
                            Package = "NTLM",
                            Credential = new NetworkCredential(userName, password, domain),
                            TargetName = "TERMSRV/" + host,
                            RequiredProtectionLevel = ProtectionLevel.EncryptAndSign,
                        };
                        using (var auth = new NegotiateAuthentication(options))
                        {
                            NegotiateAuthenticationStatusCode status;
                            byte[] negotiate = auth.GetOutgoingBlob(ReadOnlySpan<byte>.Empty, out status);
                            if (negotiate == null || status != NegotiateAuthenticationStatusCode.ContinueNeeded)
                            {
                                result.Detail = "Local NTLM could not start: " + status + "."; return result;
                            }
                            Send(tls, EncodeTsRequest(CredSspVersion, negotiate, null, null));
                            TsRequest challenge = DecodeTsRequest(ReadDer(tls));
                            result.ServerCredSspVersion = challenge.Version;
                            if (challenge.ErrorCode.HasValue || challenge.NegoToken == null)
                            {
                                result.ServerErrorCode = challenge.ErrorCode;
                                result.Detail = "The server sent no NTLM challenge" + (challenge.ErrorCode.HasValue ? " (" + StatusName(challenge.ErrorCode.Value) + ")." : ".");
                                return result;
                            }
                            byte[] authenticate = auth.GetOutgoingBlob(challenge.NegoToken, out status);
                            if (authenticate == null || status != NegotiateAuthenticationStatusCode.Completed)
                            {
                                result.Detail = "Local NTLM could not answer the challenge: " + status + "."; return result;
                            }
                            bool hashed = challenge.Version >= 5;
                            byte[] nonce = hashed ? RandomNumberGenerator.GetBytes(32) : null;
                            byte[] clientBinding = hashed ? ClientBindingHash(nonce, publicKey) : publicKey;
                            var sealedKey = new ArrayBufferWriter<byte>();
                            if (auth.Wrap(clientBinding, sealedKey, true, out bool encrypted) != NegotiateAuthenticationStatusCode.Completed || !encrypted)
                            {
                                result.Detail = "Local NTLM could not seal the public-key binding."; return result;
                            }
                            Send(tls, EncodeTsRequest(CredSspVersion, authenticate, sealedKey.WrittenSpan.ToArray(), nonce));

                            TsRequest answer = ReadAuthenticateAnswer(tls, challenge.Version, result);
                            if (answer == null) return result;
                            if (answer.ErrorCode.HasValue)
                            {
                                result.ServerErrorCode = answer.ErrorCode;
                                result.Outcome = IsCredentialRefusal(answer.ErrorCode.Value) ? "Rejected" : "Error";
                                result.Detail = "The server refused the logon: " + StatusName(answer.ErrorCode.Value) + ".";
                                return result;
                            }
                            if (answer.PubKeyAuth == null) { result.Detail = "The server answered without pubKeyAuth."; return result; }
                            var opened = new ArrayBufferWriter<byte>();
                            if (auth.Unwrap(answer.PubKeyAuth, opened, out bool wasEncrypted) != NegotiateAuthenticationStatusCode.Completed || !wasEncrypted)
                            {
                                result.Detail = "The server's pubKeyAuth did not decrypt, or was not sealed (MS-CSSP requires an encrypted binding)."; return result;
                            }
                            byte[] expected;
                            if (hashed) expected = ServerBindingHash(nonce, publicKey);
                            else { expected = (byte[])publicKey.Clone(); expected[0]++; }
                            if (!opened.WrittenSpan.SequenceEqual(expected))
                            {
                                result.Detail = "The server's pubKeyAuth does not match this TLS key (possible interception)."; return result;
                            }
                            // Stop here: TSCredentials are never sent, so no interactive logon or session follows.
                            result.Stage = "Done";
                            result.Outcome = "Accepted";
                            result.Detail = "NLA accepted the credential; the server proved the TLS key binding. No session was created.";
                            return result;
                        }
                    }
                }
                catch (Exception e)
                {
                    result.Outcome = "Error";
                    result.Detail = e.GetType().Name + " at " + result.Stage + ": " + e.Message;
                    return result;
                }
                finally { serverCert?.Dispose(); }
            }
        }
    }
}
