PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id          TEXT PRIMARY KEY,
    mode                TEXT NOT NULL,            -- 'live' | 'import'
    preset_name         TEXT NOT NULL,
    started_at_iso      TEXT NOT NULL,
    ended_at_iso        TEXT,
    source_video        TEXT,                     -- 'screen_roi' | 'webcam:0' | filename
    source_audio        TEXT,                     -- 'WASAPI Loopback' | 'CABLE Output' | 'embedded'
    prior_deception     REAL NOT NULL,
    prior_script        REAL NOT NULL,
    notes               TEXT
);

CREATE TABLE IF NOT EXISTS baselines (
    baseline_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    branch              TEXT NOT NULL,            -- 'deception' | 'script'
    window_start_ms     INTEGER NOT NULL,
    window_end_ms       INTEGER NOT NULL,
    sample_count        INTEGER NOT NULL,
    shrinkage_alpha     REAL NOT NULL,
    used_identity_fb    INTEGER NOT NULL,         -- 0/1 boolean
    profile_json        TEXT NOT NULL             -- medians, scaled_mads, corr_matrix, cue_names
);

CREATE TABLE IF NOT EXISTS telemetry_frames (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    ts_ms               INTEGER NOT NULL,
    confidence          REAL NOT NULL,
    blink_rate_bpm      REAL,
    blink_delta         REAL,
    head_motion_rms     REAL,
    gaze_x_norm         REAL,
    f0_semitones        REAL,
    vocal_tension       REAL,
    sweep_periodicity   REAL,
    posterior_d         REAL NOT NULL,
    posterior_r         REAL NOT NULL,
    integrity_union     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_session_ts ON telemetry_frames(session_id, ts_ms);

CREATE TABLE IF NOT EXISTS turn_probes (
    probe_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_index          INTEGER NOT NULL,
    question_end_ms     INTEGER NOT NULL,
    answer_start_ms     INTEGER,
    answer_end_ms       INTEGER,
    response_latency_s  REAL,
    msg_duration_s      REAL,
    pre_onset_clicks    REAL,
    boundary_pause_rat  REAL,
    turn_llr            REAL,
    chain_posterior_d   REAL,
    tail_p_value        REAL,
    bh_fdr_pass         INTEGER                   -- NULL in live mode; 0/1 after offline audit
);

CREATE TABLE IF NOT EXISTS events (
    event_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id          TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    ts_ms               INTEGER NOT NULL,
    event_type          TEXT NOT NULL,            -- CALIBRATED|PROBE_MARKED|PROBE_ALERT|SCRIPT_PATTERN|REGIME_SHIFT
    severity            TEXT NOT NULL,            -- info|probe|script|shift
    score_value         REAL,
    payload_json        TEXT NOT NULL             -- triggering cues, log-odds breakdown, summary text
);
