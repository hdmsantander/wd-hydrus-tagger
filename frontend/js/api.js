/**
 * Backend API client module.
 */

const BASE = '';

/** Set from app bootstrap to show offline UI on network failures (debounced in server_offline). */
let _onFetchNetworkError = null;

export function setFetchNetworkErrorHandler(fn) {
    _onFetchNetworkError = typeof fn === 'function' ? fn : null;
}

async function request(method, path, body = null) {
    const opts = {
        method,
        headers: { 'Content-Type': 'application/json' },
    };
    if (body) opts.body = JSON.stringify(body);
    let resp;
    try {
        resp = await fetch(`${BASE}${path}`, opts);
    } catch (err) {
        _onFetchNetworkError?.();
        throw err;
    }
    const text = await resp.text();
    if (!text) {
        return {
            success: false,
            error: resp.ok ? 'Empty response' : `Empty response (HTTP ${resp.status})`,
        };
    }
    let data;
    try {
        data = JSON.parse(text);
    } catch {
        return { success: false, error: text.length > 200 ? `${text.slice(0, 200)}…` : text };
    }
    if (!resp.ok) {
        const errMsg = typeof data?.error === 'string' ? data.error : null;
        const detail = data?.detail;
        let detailStr = null;
        if (Array.isArray(detail)) {
            detailStr = detail.map((d) => (d && d.msg) || JSON.stringify(d)).join('; ');
        } else if (typeof detail === 'string') {
            detailStr = detail;
        } else if (detail != null) {
            detailStr = JSON.stringify(detail);
        }
        return {
            success: false,
            error: errMsg || detailStr || `Request failed (HTTP ${resp.status})`,
        };
    }
    return data;
}

export const api = {
    // Connection
    testConnection: (url, apiKey) =>
        request('POST', '/api/connection/test', { url, api_key: apiKey }),

    getServices: () =>
        request('GET', '/api/connection/services'),

    // Files
    searchFiles: (tags, fileSortType = null) =>
        request('POST', '/api/files/search', { tags, file_sort_type: fileSortType }),

    getMetadata: (fileIds) =>
        request('POST', '/api/files/metadata', { file_ids: fileIds }),

    thumbnailUrl: (fileId) =>
        `${BASE}/api/files/${fileId}/thumbnail`,

    fileUrl: (fileId) =>
        `${BASE}/api/files/${fileId}`,

    // Tagger
    listModels: () =>
        request('GET', '/api/tagger/models'),

    getTaggingSessionStatus: () =>
        request('GET', '/api/tagger/session/status'),

    downloadModel: (name) =>
        request('POST', `/api/tagger/models/${name}/download`),

    /**
     * Validate ONNX+CSV on disk; optional Hub revision check (network).
     * @param {{ checkRemote?: boolean, modelName?: string }} [opts]
     */
    verifyModels(opts = {}) {
        const body = { check_remote: !!opts.checkRemote };
        if (opts.modelName) {
            body.model_name = opts.modelName;
        }
        return request('POST', '/api/tagger/models/verify', body);
    },

    loadModel: (name) =>
        request('POST', `/api/tagger/models/${name}/load`),

    predict: (fileIds, generalThreshold, characterThreshold, batchSize = null, opts = {}) => {
        const body = {
            file_ids: fileIds,
            general_threshold: generalThreshold,
            character_threshold: characterThreshold,
        };
        if (batchSize != null && Number.isFinite(batchSize) && batchSize > 0) {
            body.batch_size = batchSize;
        }
        if (opts && opts.modelName) {
            body.model_name = opts.modelName;
        }
        if (opts && opts.serviceKey) {
            body.service_key = opts.serviceKey;
        }
        return request('POST', '/api/tagger/predict', body);
    },

    applyTags: (results, serviceKey) =>
        request('POST', '/api/tagger/apply', { results, service_key: serviceKey }),

    // Config
    getConfig: () =>
        request('GET', '/api/config'),

    updateConfig: (updates) =>
        request('PATCH', '/api/config', updates),

    getAppStatus: () => request('GET', '/api/app/status'),

    shutdownApp: () => request('POST', '/api/app/shutdown'),

    /**
     * Batched tagging with optional cancel. First outbound message is the run payload.
     * @param {object} payload — action: 'run' added if missing
     * @param {object} [callbacks] — onProgress, onTagsApplied
     */
    startTaggingWebSocket(payload, callbacks = {}) {
        const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const ws = new WebSocket(`${proto}//${location.host}/api/tagger/ws/progress`);
        const body = { action: 'run', ...payload };

        const sendControl = (action, extra = {}) => {
            try {
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ action, ...extra }));
                }
            } catch (_) {
                /* ignore */
            }
        };

        const cancel = () => sendControl('cancel');
        const pause = () => sendControl('pause');
        const resume = () => sendControl('resume');
        const flush = () => sendControl('flush');
        const retryHydrus = () => sendControl('retry_hydrus');
        const tuningAck = (approved = true) => sendControl('tuning_ack', { approved });

        const markController = () => {
            try {
                sessionStorage.setItem('wd_tagger_controller', '1');
            } catch (_) {
                /* private mode */
            }
        };
        const clearController = () => {
            try {
                sessionStorage.removeItem('wd_tagger_controller');
            } catch (_) {
                /* ignore */
            }
        };

        const done = new Promise((resolve, reject) => {
            let settled = false;
            const finish = (fn, value) => {
                if (settled) return;
                settled = true;
                fn(value);
            };
            ws.onmessage = (ev) => {
                let msg;
                try {
                    msg = JSON.parse(ev.data);
                } catch {
                    return;
                }

                if (
                    msg.type === 'progress'
                    || msg.type === 'file'
                    || msg.type === 'tags_applied'
                    || msg.type === 'stopping'
                    || msg.type === 'server_shutting_down'
                ) {
                    markController();
                }

                if (msg.type === 'queue_plan') {
                    callbacks.onQueuePlan?.(msg);
                }
                if (msg.type === 'control_ack') {
                    callbacks.onControlAck?.(msg);
                }
                if (msg.type === 'tuning_timeout') {
                    callbacks.onTuningTimeout?.(msg);
                }
                if (msg.type === 'progress' || msg.type === 'file' || msg.type === 'heartbeat') {
                    callbacks.onProgress?.(msg);
                }
                if (msg.type === 'tags_applied') {
                    callbacks.onTagsApplied?.(msg);
                }
                if (msg.type === 'stopping') {
                    callbacks.onStopping?.(msg);
                }
                if (msg.type === 'server_shutting_down') {
                    callbacks.onServerShuttingDown?.(msg);
                }
                if (msg.type === 'hydrus_unreachable') {
                    callbacks.onHydrusUnreachable?.(msg);
                    return;
                }
                if (msg.type === 'hydrus_waiting') {
                    callbacks.onHydrusWaiting?.(msg);
                    return;
                }
                if (msg.type === 'hydrus_recovered') {
                    callbacks.onHydrusRecovered?.(msg);
                    return;
                }

                if (msg.type === 'error') {
                    if (msg.code === 'tagging_busy') {
                        const err = new Error(
                            msg.message || 'Tagging already in progress in another tab',
                        );
                        err.code = 'tagging_busy';
                        err.snapshot = msg.snapshot;
                        finish(reject, err);
                        ws.close();
                        return;
                    }
                    if (msg.code === 'empty_queue' || msg.code === 'invalid_file_ids') {
                        clearController();
                        finish(reject, new Error(msg.message || 'Invalid tagging request'));
                        ws.close();
                        return;
                    }
                    if (Array.isArray(msg.partial_results)) {
                        clearController();
                        finish(resolve, {
                            type: 'stopped',
                            stopped: true,
                            results: msg.partial_results,
                            total_processed: msg.partial_results.length,
                            total_applied: 0,
                            total_duplicates_skipped: 0,
                            pending_hydrus_files: msg.pending_hydrus_files ?? 0,
                        });
                    } else {
                        clearController();
                        finish(reject, new Error(msg.message || 'WebSocket error'));
                    }
                    ws.close();
                    return;
                }

                if (msg.type === 'complete' || msg.type === 'stopped') {
                    clearController();
                    finish(resolve, msg);
                    ws.close();
                }
            };

            ws.onerror = () => {
                clearController();
                finish(reject, new Error('WebSocket connection failed'));
                try {
                    ws.close();
                } catch (_) {
                    /* ignore */
                }
            };

            ws.onclose = () => {
                if (!settled) {
                    clearController();
                    finish(reject, new Error('Tagging WebSocket closed before the run finished'));
                }
            };

            ws.onopen = () => {
                /* Same-tab session: mark controller before first server message so polling does not flash the “other tab” banner. */
                markController();
                ws.send(JSON.stringify(body));
            };
        });

        return { ws, cancel, pause, resume, flush, retryHydrus, tuningAck, done };
    },

    // Face tagging
    faceStatus: () => request('GET', '/api/face/status'),

    faceSessionStatus: () => request('GET', '/api/face/session/status'),

    faceProviders: () => request('GET', '/api/face/providers'),

    faceListModels: () => request('GET', '/api/face/models'),

    faceVerifyModels: () => request('POST', '/api/face/models/verify'),

    faceDownloadModel: () => request('POST', '/api/face/models/download'),

    faceLoadModel: () => request('POST', '/api/face/models/load'),

    faceUnloadModel: () => request('POST', '/api/face/models/unload'),

    faceDetect: (body) => request('POST', '/api/face/detect', body),

    faceRecognize: (body) => request('POST', '/api/face/recognize', body),

    faceReset: () => request('POST', '/api/face/reset'),

    faceClean: () => request('POST', '/api/face/clean'),

    startFaceDetectWebSocket(payload, callbacks = {}) {
        const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const ws = new WebSocket(`${proto}//${location.host}/api/face/ws/progress`);
        const body = { action: 'run', ...payload };

        const cancel = () => {
            try {
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ action: 'cancel' }));
                }
            } catch (_) {
                /* ignore */
            }
        };

        const done = new Promise((resolve, reject) => {
            let settled = false;
            const finish = (fn, value) => {
                if (settled) return;
                settled = true;
                fn(value);
            };
            ws.onmessage = (ev) => {
                let msg;
                try {
                    msg = JSON.parse(ev.data);
                } catch {
                    return;
                }
                if (msg.type === 'started') {
                    callbacks.onStarted?.(msg);
                }
                if (msg.type === 'progress') {
                    callbacks.onProgress?.(msg);
                }
                if (msg.type === 'stopping') {
                    callbacks.onStopping?.(msg);
                }
                if (msg.type === 'server_shutting_down') {
                    callbacks.onServerShuttingDown?.(msg);
                }
                if (msg.type === 'error') {
                    finish(reject, new Error(msg.error || 'Face WebSocket error'));
                    ws.close();
                    return;
                }
                if (msg.type === 'complete' || msg.type === 'stopped') {
                    finish(resolve, msg);
                    ws.close();
                }
            };
            ws.onerror = () => {
                finish(reject, new Error('Face WebSocket connection failed'));
                try {
                    ws.close();
                } catch (_) {
                    /* ignore */
                }
            };
            ws.onclose = () => {
                finish(reject, new Error('Face WebSocket closed before the run finished'));
            };
            ws.onopen = () => {
                ws.send(JSON.stringify(body));
            };
        });

        return { ws, cancel, done };
    },
};
