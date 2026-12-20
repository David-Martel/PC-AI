use serde::Serialize;
use std::collections::HashMap;
use std::ffi::OsString;
use std::os::windows::ffi::OsStrExt;
use std::ptr::null;
use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
use windows_sys::Win32::System::EventLog::{
    EvtClose, EvtFormatMessage, EvtFormatMessageEvent, EvtNext, EvtOpenPublisherMetadata, EvtQuery,
    EvtQueryChannelPath, EvtQueryReverseDirection, EvtRender, EvtRenderEventXml, EVT_HANDLE,
};

const HARDWARE_PROVIDERS: &[&str] = &[
    "disk", "storahci", "nvme", "usbhub", "USB", "nvstor", "iaStor", "stornvme", "partmgr", "ntfs", "volmgr",
];

const MAX_EVENT_LIMIT: u32 = 500;
const MAX_DAYS_LIMIT: u32 = 365;
const MS_PER_DAY: u64 = 86_400_000;
const EVENT_BATCH_SIZE: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EventLogEntry {
    pub time_created: String,
    pub provider_name: String,
    pub event_id: u32,
    pub id: u32,
    pub level: u32,
    pub level_display: String,
    pub severity: String,
    pub message: String,
    pub full_message: String,
}

fn level_to_severity(level: u32) -> &'static str {
    match level {
        1 => "Critical",
        2 => "Error",
        3 => "Warning",
        4 => "Info",
        _ => "Unknown",
    }
}

fn level_to_display(level: u32) -> &'static str {
    match level {
        1 => "Critical",
        2 => "Error",
        3 => "Warning",
        4 => "Information",
        _ => "Unknown",
    }
}

/// Builds the Windows Event Log XPath query for hardware storage/USB errors and warnings.
///
/// When `days > 0`, restricts events using `timediff(@SystemTime)` (capped at 365 days
/// to avoid integer overflow).
pub(crate) fn build_hardware_event_xpath(days: u32) -> String {
    let provider_clause = HARDWARE_PROVIDERS
        .iter()
        .map(|name| format!("@Name='{name}'"))
        .collect::<Vec<_>>()
        .join(" or ");
    let level_clause = "(Level=1 or Level=2 or Level=3)";
    if days > 0 {
        let clamped_days = days.min(MAX_DAYS_LIMIT) as u64;
        let window_ms = clamped_days * MS_PER_DAY;
        format!("Event/System[Provider[{provider_clause}] and {level_clause} and TimeCreated[timediff(@SystemTime) <= {window_ms}]]")
    } else {
        format!("Event/System[Provider[{provider_clause}] and {level_clause}]")
    }
}

fn unescape_xml(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let entity = &after[..semi];
            let replacement = match entity {
                "amp" => Some("&"),
                "lt" => Some("<"),
                "gt" => Some(">"),
                "quot" => Some("\""),
                "apos" => Some("'"),
                _ => None,
            };
            if let Some(ch) = replacement {
                out.push_str(ch);
                rest = &after[semi + 1..];
                continue;
            }
            if let Some(hex) = entity.strip_prefix("#x").or_else(|| entity.strip_prefix("#X")) {
                if let Ok(code) = u32::from_str_radix(hex, 16) {
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                        rest = &after[semi + 1..];
                        continue;
                    }
                }
            } else if let Some(dec) = entity.strip_prefix('#') {
                if let Ok(code) = dec.parse::<u32>() {
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                        rest = &after[semi + 1..];
                        continue;
                    }
                }
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn extract_attr<'a>(xml: &'a str, tag: &str, attr: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let tag_start = xml.find(&open)?;
    let after_open = &xml[tag_start + open.len()..];
    let tag_end = after_open.find('>')?;
    let header = &after_open[..tag_end];
    let needle_dq = format!("{attr}=\"");
    if let Some(pos) = header.find(&needle_dq) {
        let val_start = &header[pos + needle_dq.len()..];
        let end = val_start.find('"')?;
        return Some(&val_start[..end]);
    }
    let needle_sq = format!("{attr}='");
    if let Some(pos) = header.find(&needle_sq) {
        let val_start = &header[pos + needle_sq.len()..];
        let end = val_start.find('\'')?;
        return Some(&val_start[..end]);
    }
    None
}

fn extract_tag_text<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let tag_start = xml.find(&open)?;
    let after_open = &xml[tag_start + open.len()..];
    // Ensure we matched the full tag name (followed by whitespace, '>', or '/').
    let next_ch = after_open.chars().next()?;
    if !matches!(next_ch, '>' | ' ' | '\t' | '\r' | '\n' | '/') {
        return None;
    }
    let close_angle = after_open.find('>')?;
    if close_angle > 0 && after_open.as_bytes()[close_angle - 1] == b'/' {
        return None;
    }
    let content_start = &after_open[close_angle + 1..];
    let close_tag = format!("</{tag}>");
    let end = content_start.find(&close_tag)?;
    Some(&content_start[..end])
}

fn extract_event_data_values(xml: &str) -> Vec<String> {
    let Some(start_marker) = xml.find("<EventData") else {
        return Vec::new();
    };
    let section = &xml[start_marker..];
    let end_marker = section.find("</EventData>").unwrap_or(section.len());
    let mut rest = &section[..end_marker];
    let mut values = Vec::new();

    while let Some(pos) = rest.find("<Data") {
        let after = &rest[pos + 5..];
        let Some(gt) = after.find('>') else {
            break;
        };
        if gt > 0 && after.as_bytes()[gt - 1] == b'/' {
            rest = &after[gt + 1..];
            continue;
        }
        let body = &after[gt + 1..];
        let Some(close) = body.find("</Data>") else {
            break;
        };
        let raw_val = body[..close].trim();
        if !raw_val.is_empty() {
            let unescaped = unescape_xml(raw_val);
            if let Some(name) = extract_attr(&rest[pos..pos + 5 + gt + 1], "Data", "Name") {
                values.push(format!("{name}={unescaped}"));
            } else {
                values.push(unescaped);
            }
        }
        rest = &body[close + 7..];
    }

    values
}

/// Parses a Windows Event Log XML document rendered by `EvtRender(EvtRenderEventXml)`.
///
/// Returns `None` if the XML does not contain a `<System>` section with a provider name
/// or timestamp.
pub(crate) fn parse_event_xml(xml: &str) -> Option<EventLogEntry> {
    if !xml.contains("<Event") || !xml.contains("<System>") && !xml.contains("<System ") {
        return None;
    }

    let provider_name = extract_attr(xml, "Provider", "Name")
        .map(unescape_xml)
        .filter(|s| !s.is_empty())?;
    let time_created = extract_attr(xml, "TimeCreated", "SystemTime")
        .map(unescape_xml)
        .filter(|s| !s.is_empty())?;
    let event_id = extract_tag_text(xml, "EventID")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let level = extract_tag_text(xml, "Level")
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);

    let data_values = extract_event_data_values(xml);
    let full_message = if !data_values.is_empty() {
        format!("{provider_name} Event {event_id}: {}", data_values.join("; "))
    } else {
        format!("{provider_name} Event {event_id}")
    };
    let message = first_line(&full_message);

    Some(EventLogEntry {
        time_created,
        provider_name,
        event_id,
        id: event_id,
        level,
        level_display: level_to_display(level).to_string(),
        severity: level_to_severity(level).to_string(),
        message,
        full_message,
    })
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default()
        .to_string()
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsString::from(s).encode_wide().chain(Some(0)).collect()
}

fn render_event_xml(h_event: EVT_HANDLE) -> Option<String> {
    let mut buffer_used: u32 = 0;
    let mut prop_count: u32 = 0;
    let mut buf = vec![0u16; 4096];

    // SAFETY: `h_event` is an open handle from `EvtNext`; `buf` holds `buf.len() * 2` writable bytes
    // and out-pointers `buffer_used` / `prop_count` are valid.
    let ok = unsafe {
        EvtRender(
            0,
            h_event,
            EvtRenderEventXml,
            (buf.len() * 2) as u32,
            buf.as_mut_ptr().cast(),
            &mut buffer_used,
            &mut prop_count,
        )
    };
    if ok == 0 {
        // SAFETY: Querying thread-local Win32 error code after failed `EvtRender`.
        let err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        if err != ERROR_INSUFFICIENT_BUFFER || buffer_used == 0 {
            return None;
        }
        let u16_len = (buffer_used as usize).div_ceil(2);
        buf.resize(u16_len, 0);
        // SAFETY: `buf` was resized to hold at least `buffer_used` bytes requested by `EvtRender`.
        let retry_ok = unsafe {
            EvtRender(
                0,
                h_event,
                EvtRenderEventXml,
                (buf.len() * 2) as u32,
                buf.as_mut_ptr().cast(),
                &mut buffer_used,
                &mut prop_count,
            )
        };
        if retry_ok == 0 {
            return None;
        }
    }

    let units = (buffer_used as usize / 2).min(buf.len());
    let len = buf[..units].iter().position(|&c| c == 0).unwrap_or(units);
    Some(String::from_utf16_lossy(&buf[..len]))
}

fn format_event_message(
    h_event: EVT_HANDLE,
    provider_name: &str,
    publisher_cache: &mut HashMap<String, EVT_HANDLE>,
) -> Option<String> {
    let h_meta = *publisher_cache.entry(provider_name.to_string()).or_insert_with(|| {
        let provider_w = to_wide_null(provider_name);
        // SAFETY: `provider_w` is NUL-terminated UTF-16; returned handle is cached and closed via `EvtClose`.
        unsafe { EvtOpenPublisherMetadata(0, provider_w.as_ptr(), null(), 0, 0) }
    });
    if h_meta == 0 {
        return None;
    }

    let mut buffer_used: u32 = 0;
    let mut buf = vec![0u16; 2048];
    // SAFETY: `h_meta` and `h_event` are valid handles; `buf` holds `buf.len()` writable `u16` elements.
    let ok = unsafe {
        EvtFormatMessage(
            h_meta,
            h_event,
            0,
            0,
            null(),
            EvtFormatMessageEvent,
            buf.len() as u32,
            buf.as_mut_ptr(),
            &mut buffer_used,
        )
    };
    if ok == 0 {
        // SAFETY: Querying thread-local Win32 error code after failed `EvtFormatMessage`.
        let err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        if err != ERROR_INSUFFICIENT_BUFFER || buffer_used == 0 {
            return None;
        }
        buf.resize(buffer_used as usize, 0);
        // SAFETY: `buf` was resized to `buffer_used` `u16` elements as requested by `EvtFormatMessage`.
        let retry_ok = unsafe {
            EvtFormatMessage(
                h_meta,
                h_event,
                0,
                0,
                null(),
                EvtFormatMessageEvent,
                buf.len() as u32,
                buf.as_mut_ptr(),
                &mut buffer_used,
            )
        };
        if retry_ok == 0 {
            return None;
        }
    }

    let units = (buffer_used as usize).min(buf.len());
    let len = buf[..units].iter().position(|&c| c == 0).unwrap_or(units);
    let formatted = String::from_utf16_lossy(&buf[..len]).trim().to_string();
    if formatted.is_empty() {
        None
    } else {
        Some(formatted)
    }
}

pub fn sample_hardware_events(days: u32, max_events: u32) -> Vec<EventLogEntry> {
    let limit = max_events.min(MAX_EVENT_LIMIT) as usize;
    if limit == 0 {
        return Vec::new();
    }

    let mut entries = Vec::with_capacity(limit.min(64));
    let channel_u16 = to_wide_null("System");
    let query_u16 = to_wide_null(&build_hardware_event_xpath(days));

    // SAFETY: `channel_u16` and `query_u16` are NUL-terminated UTF-16; returned handle is closed with `EvtClose`.
    let h_query = unsafe {
        EvtQuery(
            0,
            channel_u16.as_ptr(),
            query_u16.as_ptr(),
            EvtQueryChannelPath | EvtQueryReverseDirection,
        )
    };
    if h_query == 0 {
        return entries;
    }

    let mut publisher_cache: HashMap<String, EVT_HANDLE> = HashMap::new();
    let mut h_events = [0isize; EVENT_BATCH_SIZE];

    while entries.len() < limit {
        let remaining = (limit - entries.len()).min(EVENT_BATCH_SIZE) as u32;
        let mut events_returned: u32 = 0;

        // SAFETY: `h_query` is open, `h_events` holds `EVENT_BATCH_SIZE >= remaining` entries,
        // and each returned event handle is closed with `EvtClose` in the loop below.
        let ok = unsafe { EvtNext(h_query, remaining, h_events.as_mut_ptr(), 1000, 0, &mut events_returned) };
        if ok == 0 || events_returned == 0 {
            break;
        }

        for &h_event in &h_events[..events_returned as usize] {
            if let Some(xml) = render_event_xml(h_event) {
                if let Some(mut entry) = parse_event_xml(&xml) {
                    if let Some(formatted) = format_event_message(h_event, &entry.provider_name, &mut publisher_cache) {
                        entry.message = first_line(&formatted);
                        entry.full_message = formatted;
                    }
                    entries.push(entry);
                }
            }
            // SAFETY: Every handle returned by `EvtNext` must be closed with `EvtClose`.
            unsafe {
                EvtClose(h_event);
            }
        }
    }

    for h_meta in publisher_cache.into_values() {
        if h_meta != 0 {
            // SAFETY: Every non-zero handle returned by `EvtOpenPublisherMetadata` must be closed with `EvtClose`.
            unsafe {
                EvtClose(h_meta);
            }
        }
    }

    // SAFETY: `h_query` is a non-zero handle returned by `EvtQuery` and closed exactly once.
    unsafe {
        EvtClose(h_query);
    }

    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_hardware_event_xpath_includes_window_and_providers() {
        let q = build_hardware_event_xpath(7);
        assert!(q.contains("Event/System[Provider["));
        assert!(q.contains("@Name='disk'"));
        assert!(q.contains("@Name='stornvme'"));
        assert!(q.contains("(Level=1 or Level=2 or Level=3)"));
        assert!(q.contains(&format!("timediff(@SystemTime) <= {}", 7u64 * MS_PER_DAY)));

        let unbounded = build_hardware_event_xpath(0);
        assert!(!unbounded.contains("timediff"));

        let clamped = build_hardware_event_xpath(9999);
        assert!(clamped.contains(&format!("timediff(@SystemTime) <= {}", 365u64 * MS_PER_DAY)));
    }

    #[test]
    fn test_parse_event_xml_extracts_fields_entities_and_levels() {
        let xml = r#"<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'>
            <System>
                <Provider Name='disk'/>
                <EventID Qualifiers='49156'>11</EventID>
                <Level>2</Level>
                <TimeCreated SystemTime='2026-12-19T18:22:33.1234567Z'/>
            </System>
            <EventData>
                <Data>\Device\Harddisk1\DR1</Data>
                <Data Name='Reason'>Controller &amp; bus &lt;timeout&gt;</Data>
            </EventData>
        </Event>"#;

        let entry = parse_event_xml(xml).expect("valid XML should parse");
        assert_eq!(entry.provider_name, "disk");
        assert_eq!(entry.event_id, 11);
        assert_eq!(entry.id, 11);
        assert_eq!(entry.level, 2);
        assert_eq!(entry.level_display, "Error");
        assert_eq!(entry.severity, "Error");
        assert_eq!(entry.time_created, "2026-12-19T18:22:33.1234567Z");
        assert!(entry.full_message.contains(r"\Device\Harddisk1\DR1"));
        assert!(entry.full_message.contains("Reason=Controller & bus <timeout>"));
        assert!(!entry.message.contains("formatting pending"));
    }

    #[test]
    fn test_parse_event_xml_level_mappings_and_negative_control() {
        for (lvl, expected_sev, expected_display) in [
            (1, "Critical", "Critical"),
            (2, "Error", "Error"),
            (3, "Warning", "Warning"),
            (4, "Info", "Information"),
            (9, "Unknown", "Unknown"),
        ] {
            let xml = format!(
                r#"<Event><System><Provider Name="nvme"/><EventID>51</EventID><Level>{lvl}</Level><TimeCreated SystemTime="2026-12-19T00:00:00Z"/></System></Event>"#
            );
            let entry = parse_event_xml(&xml).expect("should parse");
            assert_eq!(entry.severity, expected_sev);
            assert_eq!(entry.level_display, expected_display);
            assert_eq!(entry.full_message, "nvme Event 51");
        }

        assert!(parse_event_xml("<NotAnEvent/>").is_none());
        assert!(parse_event_xml("<Event><System></System></Event>").is_none());
    }

    #[test]
    fn test_event_log_entry_serialization() {
        let entry = EventLogEntry {
            time_created: "2026-12-19T08:00:00Z".to_string(),
            provider_name: "TestProvider".to_string(),
            event_id: 100,
            id: 100,
            level: 3,
            level_display: "Warning".to_string(),
            severity: "Warning".to_string(),
            message: "Test event message".to_string(),
            full_message: "Test event message".to_string(),
        };

        let json = serde_json::to_string(&entry).expect("Should serialize");
        assert!(json.contains("\"provider_name\":\"TestProvider\""));
        assert!(json.contains("\"event_id\":100"));
        assert!(json.contains("\"id\":100"));
        assert!(json.contains("\"level_display\":\"Warning\""));
        assert!(json.contains("\"severity\":\"Warning\""));
    }

    #[test]
    fn test_sample_hardware_events_never_returns_stub_placeholder() {
        let entries = sample_hardware_events(1, 5);
        for entry in entries {
            assert_ne!(entry.provider_name, "HardwareSource");
            assert_ne!(entry.time_created, "2026-01-31");
            assert!(!entry.message.contains("formatting pending"));
            assert!(!entry.time_created.is_empty());
        }
    }
}
