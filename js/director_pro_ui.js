import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SEG_COLORS = ["#2b7a58", "#2d6a9f", "#7d54a8", "#a86b2d", "#2d8a8a", "#9f4b67"];
const MODE_SHORT = { t2v: "T2V", i2v: "I2V", ref2v: "Ref2V" };

// Match core.plan._normalize_task_type for short keys and translated labels.
function normalizeMode(raw, fallback) {
    const key = String(raw || "").trim().toLowerCase().split(/[\s·—–,-]/, 1)[0];
    if (key === "t2v" || key.startsWith("文生")) return "t2v";
    if (key === "i2v" || key === "fl2v" || /^(图生|首尾)/.test(key)) return "i2v";
    if (key === "ref2v" || key === "r2v" || key.startsWith("参考")) return "ref2v";
    return fallback;
}

function segmentMode(seg, fallback = "ref2v") {
    return normalizeMode(seg.taskType || seg.task_type || seg.type || seg.taskKey, fallback);
}

function calcFramesFromSeconds(seconds, fps) {
    const s = Math.max(0.1, Number(seconds) || 3.0);
    const fRate = Math.max(1, Number(fps) || 24);
    // Match Python round() in frames_for_seconds on half-frame boundaries.
    const raw = s * fRate;
    const req = raw % 1 === 0.5 && Math.floor(raw) % 2 === 0 ? Math.floor(raw) : Math.round(raw);
    const n = Math.max(0, Math.round((req - 5) / 17));
    return Math.min(14400 - ((14400 - 5) % 17), Math.max(5, 17 * n + 5));
}

const I18N = {
    zh: {
        addSeg: "+ 添加素材组",
        delSeg: "删除选中组",
        langBtn: "EN",
        taskLbl: "类型",
        taskHint: "仅切换本组类型，保留已上传的素材。",
        mixed: "混合模式",
        durLbl: "时长(秒)",
        fpsLbl: "帧率",
        audioLbl: "声音",
        audioGen: "生成",
        audioForced: "原声",
        audioNone: "静音",
        framesBadge: (f) => `${f} 帧`,
        wiredBanner: "已连接外部 shot_groups（积木模式优先），下方列表暂不生效。",
        commonOn: "公共参数（所有素材组共享：已启用）",
        commonOff: "公共参数（所有素材组共享：未启用）",
        enableCommon: "启用公共参数",
        disableCommon: "关闭公共参数",
        commonMedia: "公共参考图 / 视频 / 音频（仅 Ref2V）",
        commonPromptPh: "公共提示词（如 <Picture 1> 人物外貌锁死，会拼接到每组前面）",
        commonPic: "公共图1",
        commonVid: "公共视频1",
        commonAud: "公共音频1",
        linkPrevious: "衔接上一组", linkHint: "按导演台的衔接方式执行。全局关闭时不生效。",
        segTitle: (i) => `素材组 ${i}`,
        kfTitle: "首帧 / 尾帧（留空则按段间衔接）",
        firstFrame: "首帧 (First Frame)",
        lastFrame: "尾帧 (Last Frame)",
        refPics: "参考图片 (&lt;Picture 1..9&gt;)",
        refVids: "参考视频 (&lt;Video 1..3&gt;)",
        refAuds: "参考音频 (&lt;Audio 1..3&gt;)",
        picSlot: (i) => `图片${i}`,
        vidSlot: (i) => `视频${i}`,
        audSlot: (i) => `音频${i}`,
        morePics: "展开更多图片",
        promptTitle: "本组提示词",
        promptHintI2V: "描述首尾帧之间的动作与声音",
        promptHintR2V: "可用 &lt;Picture 1&gt; / &lt;Video 1&gt; / &lt;Audio 1&gt;",
        promptHintT2V: "纯文生画面、动作、运镜与声音",
        promptPh: "输入本组提示词...",
        t2vHint: "文生视频模式 (T2V)：只需填写本组时长与提示词，无需上传参考媒体。",
        swapPinsLbl: "人物替换",
        swapControlledExt: "换人和锁帧由外部 pins_cfg 控制",
        swapOn: "启用",
        swapOff: "禁用",
        pinsPh: "如 0 或 none,0",
        statusReady: (n, sec, f, fps) => `状态：就绪 (${n} 组启用 · ${sec.toFixed(1)}s · 约 ${f} 帧 @ ${fps}fps)`,
        modeRef2V: "参考生视频 Ref2V",
        modeI2V: "图生视频 I2V",
        modeT2V: "文生视频 T2V",
        pickerTitle: (k) => `选择或上传 ${k} (ComfyUI input/)`,
        uploadLocal: "本地上传...",
        uploading: "上传中...",
        close: "关闭",
        searchPh: "过滤文件名...",
        loading: "加载中...",
        emptyDir: "input/ 目录下没有匹配文件，请点右上角「本地上传...」",
        clickPick: "点击选择或上传",
    },
    en: {
        addSeg: "+ Add Segment",
        delSeg: "Delete Selected",
        langBtn: "中文",
        taskLbl: "Type",
        taskHint: "Change only this segment. Switching keeps uploaded media.",
        mixed: "Mixed",
        durLbl: "Sec",
        fpsLbl: "FPS",
        audioLbl: "Audio",
        audioGen: "generate",
        audioForced: "forced",
        audioNone: "none",
        framesBadge: (f) => `${f} frames`,
        wiredBanner: "External shot_groups connected (wiring mode takes priority); UI list below is bypassed.",
        commonOn: "Shared Params (Common across segments: ON)",
        commonOff: "Shared Params (Common across segments: OFF)",
        enableCommon: "Enable Shared",
        disableCommon: "Disable Shared",
        commonMedia: "Shared Picture / Video / Audio (Ref2V only)",
        commonPromptPh: "Shared prompt (e.g., <Picture 1> identity anchor, prepended to each segment)",
        commonPic: "Shared Pic 1",
        commonVid: "Shared Video 1",
        commonAud: "Shared Audio 1",
        linkPrevious: "Continue", linkHint: "Continue from the preceding enabled segment unless global continuity is off.",
        segTitle: (i) => `Segment ${i}`,
        kfTitle: "First / Last Frame (leave empty for continuity)",
        firstFrame: "First Frame",
        lastFrame: "Last Frame",
        refPics: "Reference Pictures (&lt;Picture 1..9&gt;)",
        refVids: "Reference Videos (&lt;Video 1..3&gt;)",
        refAuds: "Reference Audios (&lt;Audio 1..3&gt;)",
        picSlot: (i) => `Picture ${i}`,
        vidSlot: (i) => `Video ${i}`,
        audSlot: (i) => `Audio ${i}`,
        morePics: "More Pictures",
        promptTitle: "Segment Prompt",
        promptHintI2V: "Describe motion and audio between keyframes",
        promptHintR2V: "Use &lt;Picture 1&gt; / &lt;Video 1&gt; / &lt;Audio 1&gt;",
        promptHintT2V: "Describe scene, camera, action, and sound",
        promptPh: "Enter segment prompt...",
        t2vHint: "Text-to-Video (T2V): only duration and prompt are needed.",
        swapPinsLbl: "Swap",
        swapControlledExt: "Swap and pins controlled by pins_cfg",
        swapOn: "Enabled",
        swapOff: "Disabled",
        pinsPh: "e.g. 0 or none,0",
        statusReady: (n, sec, f, fps) => `Status: Ready (${n} enabled · ${sec.toFixed(1)}s · ${f}f @ ${fps}fps)`,
        modeRef2V: "Ref2V",
        modeI2V: "I2V",
        modeT2V: "T2V",
        pickerTitle: (k) => `Select or Upload ${k} (ComfyUI input/)`,
        uploadLocal: "Upload File...",
        uploading: "Uploading...",
        close: "Close",
        searchPh: "Filter filenames...",
        loading: "Loading...",
        emptyDir: "No matching files in input/. Click 'Upload File...' above.",
        clickPick: "Click to select or upload",
    },
};

function ensureStyles() {
    if (document.getElementById("tela-pro-director-styles")) return;
    const style = document.createElement("style");
    style.id = "tela-pro-director-styles";
    style.textContent = `
        .tp-wrap {
            box-sizing: border-box;
            width: 100%;
            font-family: system-ui, -apple-system, sans-serif;
            font-size: 12px;
            color: #e4e8f0;
            background: #14171d;
            border: 1px solid #2b323f;
            border-radius: 8px;
            padding: 10px;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .tp-wrap.wired-disabled { opacity: 0.45; pointer-events: none; }
        .tp-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
        .tp-toolbar-left, .tp-toolbar-right { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
        .tp-badge { font-size: 11px; color: #8ee0b2; font-weight: 600; }
        .tp-btn {
            background: #232a36; color: #e4e8f0; border: 1px solid #384357;
            border-radius: 5px; padding: 4px 9px; cursor: pointer; font-size: 11px;
        }
        .tp-btn:hover { background: #2f3848; }
        .tp-btn.primary { background: #226b49; border-color: #349668; color: #fff; font-weight: 600; }
        .tp-btn.primary:hover { background: #298259; }
        .tp-btn.danger { background: #64262b; border-color: #8c373e; }
        .tp-btn:disabled { opacity: 0.4; cursor: not-allowed; }
        .tp-timeline-bar {
            background: #0d1014; border: 1px solid #272e3a; border-radius: 6px;
            padding: 6px; display: flex; flex-direction: column; gap: 4px;
        }
        .tp-ruler { display: flex; justify-content: space-between; font-size: 10px; color: #7d8799; }
        .tp-track { display: flex; position: relative; gap: 3px; min-height: 44px; align-items: stretch; overflow-x: auto; }
        .tp-seg-block {
            border-radius: 4px; padding: 4px 6px; cursor: pointer;
            display: flex; flex-direction: column; justify-content: space-between;
            overflow: hidden; border: 2px solid transparent; min-width: 48px;
        }
        .tp-seg-block.selected { border-color: #9ff7c6; box-shadow: 0 0 0 1px rgba(159,247,198,0.4); }
        .tp-seg-block-top { font-size: 10px; font-weight: 700; color: #fff; }
        .tp-seg-block-sub { font-size: 10px; color: rgba(255,255,255,0.82); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .tp-common-box {
            background: #191f29; border: 1px solid #2a3446; border-radius: 6px;
            padding: 8px; display: flex; flex-direction: column; gap: 6px;
        }
        .tp-common-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
        .tp-common-title { font-weight: 600; color: #9fc5f8; font-size: 12px; }
        .tp-card {
            background: #1a1f27; border: 1px solid #2e664b; border-radius: 6px;
            padding: 9px; display: flex; flex-direction: column; gap: 8px;
        }
        .tp-card-head {
            display: flex; align-items: center; justify-content: space-between;
            gap: 8px; border-bottom: 1px solid #28303d; padding-bottom: 6px; flex-wrap: wrap;
        }
        .tp-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
        .tp-row label { display: flex; align-items: center; gap: 4px; font-size: 11px; color: #b7c0d0; }
        .tp-input, .tp-select, .tp-textarea {
            background: #101318; color: #edf1f7; border: 1px solid #323b4c;
            border-radius: 4px; padding: 3px 6px; font-size: 11px; box-sizing: border-box;
        }
        .tp-task-type { cursor: pointer; }
        .tp-grid-2 { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); gap: 10px; }
        .tp-wrap .tp-version { color: #96b8e4; font-size: 11px; font-weight: 600; }
        .tp-media-sec {
            background: #13171e; border: 1px solid #262e3c; border-radius: 5px;
            padding: 6px; display: flex; flex-direction: column; gap: 5px;
        }
        .tp-media-sec-title { font-size: 11px; color: #99a5b8; font-weight: 600; display: flex; justify-content: space-between; }
        .tp-slots { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
        .tp-slots-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }
        .tp-slot {
            background: #0d1015; border: 1px dashed #374152; border-radius: 5px;
            min-height: 84px; position: relative; display: flex; flex-direction: column;
            align-items: center; justify-content: center; padding: 4px; text-align: center;
            cursor: pointer; overflow: hidden; gap: 2px;
        }
        .tp-slot.filled { border-style: solid; border-color: #3d7a5e; }
        .tp-slot img { max-width: 100%; max-height: 56px; object-fit: cover; border-radius: 3px; }
        .tp-slot video { width: 100%; height: 64px; object-fit: cover; border-radius: 3px; background: #000; display: block; }
        .tp-slot-lbl { font-size: 10px; color: #8c96a8; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .tp-slot-actions { position: absolute; top: 2px; right: 2px; z-index: 3; display: flex; gap: 2px; }
        .tp-slot-play {
            position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
            background: rgba(0,0,0,0.22); z-index: 2; pointer-events: none;
        }
        .tp-slot-play-btn {
            pointer-events: auto; width: 26px; height: 26px; border-radius: 50%;
            background: rgba(15,18,24,0.82); color: #fff; border: 1px solid rgba(255,255,255,0.28);
            font-size: 11px; display: flex; align-items: center; justify-content: center; cursor: pointer; padding: 0;
        }
        .tp-slot-play-btn:hover { background: #226b49; border-color: #8ee0b2; }
        .tp-slot-dur {
            position: absolute; bottom: 18px; right: 4px; z-index: 3;
            background: rgba(10,12,16,0.85); color: #e4e8f0; border-radius: 3px;
            font-size: 10px; padding: 0 4px; font-variant-numeric: tabular-nums; pointer-events: none;
        }
        .tp-slot.audio-slot { min-height: 62px; }
        .tp-slot.audio-slot .tp-slot-dur { position: static; margin-left: 4px; }
        .tp-slot-audio-row { display: flex; align-items: center; justify-content: center; gap: 4px; }
        .tp-slot-mini {
            background: rgba(15,18,24,0.85); color: #e4e8f0; border: 1px solid #445066;
            border-radius: 3px; font-size: 9px; padding: 1px 4px; cursor: pointer;
        }
        .tp-textarea { width: 100%; min-height: 150px; resize: vertical; font-family: inherit; line-height: 1.45; }
        .tp-status-bar {
            background: #10141a; border: 1px solid #262e3a; border-radius: 5px;
            padding: 5px 8px; font-size: 11px; color: #9ba6b8;
            display: flex; justify-content: space-between; align-items: center;
        }
        .tp-banner {
            background: #2b2314; border: 1px solid #755b23; color: #f4d37c;
            padding: 6px 8px; border-radius: 5px; font-size: 11px;
        }
        .tp-picker-modal {
            position: fixed; inset: 0; background: rgba(0,0,0,0.65); z-index: 99999;
            display: flex; align-items: center; justify-content: center;
        }
        .tp-picker-box {
            background: #171b22; border: 1px solid #394458; border-radius: 8px;
            width: 460px; max-width: 92vw; max-height: 76vh; display: flex; flex-direction: column; padding: 12px; gap: 8px;
        }
        .tp-picker-list { overflow-y: auto; max-height: 50vh; display: flex; flex-direction: column; gap: 4px; }
        .tp-picker-item {
            padding: 6px 8px; background: #1e242e; border: 1px solid #2f3848; border-radius: 4px;
            cursor: pointer; font-size: 12px; color: #e4e8f0;
        }
        .tp-picker-item:hover { background: #293342; border-color: #4b8f6f; }
    `;
    document.head.appendChild(style);
}

async function updateRuntimeLabel(label) {
    let info;
    try {
        const resp = await api.fetchApi("/tela_pro/runtime_version", { cache: "no-store" });
        if (resp.ok) info = await resp.json();
    } catch {
        // The editor must still work offline or with an older backend.
    }
    const version = /^v?(\d+\.\d+\.\d+)$/.exec(info?.version)?.[1];
    label.textContent = version ? `Tela v${version}` : "Tela —";
    label.title = Number.isInteger(info?.abi_version) ? `Tela C ABI v${info.abi_version}` : "";
}

function refreshRuntimeLabels() {
    for (const node of app.graph?._nodes || app.graph?.nodes || []) {
        if (node._telaRuntimeLabel) updateRuntimeLabel(node._telaRuntimeLabel);
    }
}

async function fetchMediaList(kind) {
    const resp = await api.fetchApi(`/tela_pro/list_media?kind=${encodeURIComponent(kind)}`);
    if (!resp.ok) return [];
    const data = await resp.json();
    return Array.isArray(data.items) ? data.items.map(item => mediaName(item)).filter(Boolean) : [];
}

async function uploadMediaFile(file) {
    const body = new FormData();
    body.append("file", file, file.name);
    const resp = await api.fetchApi("/tela_pro/upload_media", { method: "POST", body });
    if (!resp.ok) throw new Error(`Upload failed: ${resp.status}`);
    const data = await resp.json();
    const name = mediaName(data.file ?? data);
    if (!name) throw new Error("Upload returned no media filename.");
    return name;
}

function openMediaPicker(kind, t, onSelect) {
    const overlay = document.createElement("div");
    overlay.className = "tp-picker-modal";
    const box = document.createElement("div");
    box.className = "tp-picker-box";

    const top = document.createElement("div");
    top.className = "tp-toolbar";
    const title = document.createElement("strong");
    title.textContent = t.pickerTitle(kind);

    const right = document.createElement("div");
    right.className = "tp-row";
    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "tp-btn primary";
    upBtn.textContent = t.uploadLocal;
    upBtn.onclick = () => {
        const fi = document.createElement("input");
        fi.type = "file";
        fi.accept = kind === "image" ? "image/*" : (kind === "video" ? "video/*" : "audio/*,video/*");
        fi.onchange = async () => {
            const file = fi.files?.[0];
            if (!file) return;
            upBtn.textContent = t.uploading;
            try {
                const rel = await uploadMediaFile(file);
                overlay.remove();
                onSelect(rel);
            } catch (e) {
                alert(String(e));
                upBtn.textContent = t.uploadLocal;
            }
        };
        fi.click();
    };

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "tp-btn";
    closeBtn.textContent = t.close;
    closeBtn.onclick = () => overlay.remove();

    right.append(upBtn, closeBtn);
    top.append(title, right);

    const search = document.createElement("input");
    search.type = "text";
    search.className = "tp-input";
    search.placeholder = t.searchPh;

    const listEl = document.createElement("div");
    listEl.className = "tp-picker-list";
    listEl.textContent = t.loading;

    box.append(top, search, listEl);
    overlay.appendChild(box);
    overlay.onclick = (e) => { if (e.target === overlay) overlay.remove(); };
    document.body.appendChild(overlay);

    let allItems = [];
    const drawList = () => {
        const q = search.value.trim().toLowerCase();
        listEl.innerHTML = "";
        const filtered = allItems.filter((x) => !q || x.toLowerCase().includes(q)).slice(0, 120);
        if (!filtered.length) {
            listEl.textContent = t.emptyDir;
            return;
        }
        for (const rel of filtered) {
            const row = document.createElement("div");
            row.className = "tp-picker-item";
            row.textContent = rel;
            row.onclick = () => { overlay.remove(); onSelect(rel); };
            listEl.appendChild(row);
        }
    };
    search.oninput = drawList;
    fetchMediaList(kind).then((items) => { allItems = items; drawList(); });
}

function defaultSegment(taskType = "ref2v") {
    return {
        enabled: true,
        taskType,
        seconds: 3.0,
        audioMode: "generate",
        continuity: true,
        swapEnabled: false,
        prompt: "",
        refs: [],
        refVideos: [],
        refAudios: [],
        firstFrame: "",
        lastFrame: "",
    };
}

function defaultState() {
    return {
        version: 1,
        lang: "zh",
        frameRate: 24,
        global: { commonEnabled: false, prompt: "", refs: [], refVideos: [], refAudios: [] },
        segments: [defaultSegment()],
    };
}

// Old Director timelines store both the uploaded path and an unrelated display name.
// Read a path for previews without replacing the original record on save.
function mediaName(ref, depth = 0) {
    if (typeof ref === "string") return ref.trim().replaceAll("\\", "/");
    if (!ref || typeof ref !== "object" || depth > 3) return "";
    for (const key of ["imageFile", "videoFile", "audioFile"]) {
        const path = mediaName(ref[key], depth + 1);
        if (path) return path;
    }
    if (ref.type === "output" || ref.type === "temp") return "";
    for (const key of ["fileName", "filename", "file", "name"]) {
        const name = mediaName(ref[key], depth + 1);
        if (!name) continue;
        const folder = typeof ref.subfolder === "string" ? ref.subfolder.trim().replaceAll("\\", "/").replace(/\/+$/, "") : "";
        const path = folder && !name.includes("/") ? folder + "/" + name : name;
        if (path === "[object Object]" || /^(?:\/|[a-z]:)|(?:^|\/)\.\.(?:\/|$)|\[(?:temp|output)\]$/i.test(path)) return "";
        return path;
    }
    return "";
}

function mediaLists(block) {
    const copy = { ...block };
    for (const key of ["refs", "refVideos", "refAudios"]) {
        const value = copy[key];
        if (value != null && !Array.isArray(value)) copy[key] = value ? [value] : [];
    }
    return copy;
}

function parseState(raw) {
    if (!raw) return defaultState();
    try {
        const data = typeof raw === "string" ? JSON.parse(raw) : raw;
        const obj = Array.isArray(data) ? { segments: data } : data;
        const workspace = obj?.batchWorkspaces?.r2v;
        const segments = obj?.segments?.length ? obj.segments : workspace?.segments;
        if (Array.isArray(segments) && segments.length) {
            const fps = Number(obj.frameRate || 24);
            const segs = segments.map((segment) => {
                const s = mediaLists(segment);
                if (s.seconds == null) {
                    s.seconds = s.durationSec != null ? Number(s.durationSec) :
                        Number(s.frames || s.frameCount || s.length || 73) / fps;
                }
                return s;
            });
            const global = mediaLists({ ...defaultState().global, ...obj.global, ...workspace?.globalCommon });
            return {
                version: 1,
                ...obj,
                lang: obj.lang === "en" ? "en" : "zh",
                frameRate: fps,
                global,
                segments: segs,
            };
        }
    } catch (_) {}
    return defaultState();
}

function hideTimelineWidget(widget) {
    if (!widget || widget._telaProHidden) return;
    widget._telaProHidden = true;
    widget.hidden = true;
    if (!widget.options) widget.options = {};
    widget.options.hidden = true;
    // IMPORTANT: Keep widget.type intact (do NOT change to "converted-widget") so ComfyUI loadApiJson()
    // ("Load workflow in new tab" from History) still populates widget.value instead of skipping it!
    widget.computeSize = () => [0, 0];
    widget.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
    if (widget.element) widget.element.style.display = "none";
    if (widget.inputEl) widget.inputEl.style.display = "none";
}

const _mediaDurCache = new Map();

function formatMediaDur(sec) {
    if (!Number.isFinite(sec) || sec <= 0) return "";
    const s = Math.round(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}:${String(r).padStart(2, "0")}`;
}

function makeSlot(label, ref, kind, t, onChange) {
    const value = mediaName(ref);
    const slot = document.createElement("div");
    slot.className = "tp-slot" + (value ? " filled" : "");
    if (value && kind === "image") {
        const img = document.createElement("img");
        img.src = `/tela_pro/thumb?file=${encodeURIComponent(value)}`;
        img.onerror = () => {
            if (!img._retried) {
                img._retried = true;
                img.src = `/tela_pro/media?file=${encodeURIComponent(value)}`;
            } else {
                img.style.display = "none";
            }
        };
        slot.appendChild(img);
    } else if (value && kind === "video") {
        const thumbImg = document.createElement("img");
        thumbImg.src = `/tela_pro/thumb?file=${encodeURIComponent(value)}`;
        thumbImg.style.cssText = "width:100%;height:64px;object-fit:cover;border-radius:3px;display:block;";
        thumbImg.onerror = () => { thumbImg.style.display = "none"; };

        const vid = document.createElement("video");
        vid.src = `/tela_pro/media?file=${encodeURIComponent(value)}`;
        vid.preload = "metadata";
        vid.playsInline = true;
        vid.loop = true;
        vid.style.display = "none";
        slot.append(thumbImg, vid);

        const durTag = document.createElement("span");
        durTag.className = "tp-slot-dur";
        const cached = _mediaDurCache.get(value);
        if (cached) durTag.textContent = formatMediaDur(cached);
        slot.appendChild(durTag);

        const updateDur = (d) => {
            if (Number.isFinite(d) && d > 0) {
                _mediaDurCache.set(value, d);
                durTag.textContent = formatMediaDur(d);
            }
        };
        vid.onloadedmetadata = () => updateDur(vid.duration);
        if (!cached) {
            api.fetchApi(`/tela_pro/probe_video?file=${encodeURIComponent(value)}`)
                .then((r) => (r.ok ? r.json() : null))
                .then((d) => { if (d?.duration) updateDur(d.duration); })
                .catch(() => {});
        }

        const playWrap = document.createElement("div");
        playWrap.className = "tp-slot-play";
        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "tp-slot-play-btn";
        playBtn.textContent = "▶";
        playBtn.onclick = (e) => {
            e.stopPropagation();
            if (vid.paused) {
                thumbImg.style.display = "none";
                vid.style.display = "block";
                vid.play().catch(() => {});
                playBtn.textContent = "⏸";
            } else {
                vid.pause();
                playBtn.textContent = "▶";
            }
        };
        vid.onpause = () => { playBtn.textContent = "▶"; };
        vid.onplay = () => { playBtn.textContent = "⏸"; };
        playWrap.appendChild(playBtn);
        slot.appendChild(playWrap);
    } else if (value && kind === "audio") {
        slot.classList.add("audio-slot");
        const aud = document.createElement("audio");
        aud.src = `/tela_pro/media?file=${encodeURIComponent(value)}`;
        aud.preload = "metadata";
        slot.appendChild(aud);

        const row = document.createElement("div");
        row.className = "tp-slot-audio-row";

        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "tp-slot-play-btn";
        playBtn.textContent = "▶";
        playBtn.onclick = (e) => {
            e.stopPropagation();
            if (aud.paused) {
                aud.play().catch(() => {});
                playBtn.textContent = "⏸";
            } else {
                aud.pause();
                playBtn.textContent = "▶";
            }
        };
        aud.onended = () => { playBtn.textContent = "▶"; };

        const durTag = document.createElement("span");
        durTag.className = "tp-slot-dur";
        const cached = _mediaDurCache.get(value);
        if (cached) durTag.textContent = formatMediaDur(cached);

        const updateDur = (d) => {
            if (Number.isFinite(d) && d > 0) {
                _mediaDurCache.set(value, d);
                durTag.textContent = formatMediaDur(d);
            }
        };
        aud.onloadedmetadata = () => updateDur(aud.duration);
        if (!cached) {
            api.fetchApi(`/tela_pro/probe_audio?file=${encodeURIComponent(value)}`)
                .then((r) => (r.ok ? r.json() : null))
                .then((d) => { if (d?.duration) updateDur(d.duration); })
                .catch(() => {});
        }

        row.append(playBtn, durTag);
        slot.appendChild(row);
    }
    const lbl = document.createElement("div");
    lbl.className = "tp-slot-lbl";
    lbl.textContent = value ? value.split("/").pop() : label;
    lbl.title = value || t.clickPick;
    slot.appendChild(lbl);
    if (value) {
        const acts = document.createElement("div");
        acts.className = "tp-slot-actions";
        const clr = document.createElement("button");
        clr.type = "button";
        clr.className = "tp-slot-mini";
        clr.textContent = "×";
        clr.onclick = (e) => { e.stopPropagation(); onChange(""); };
        acts.appendChild(clr);
        slot.appendChild(acts);
    }
    slot.onclick = () => openMediaPicker(kind, t, onChange);
    return slot;
}

// Count shared and local references in the same order as the renderer.
function segmentRefs(common, seg, key) {
    const shared = common.commonEnabled ? common[key] || [] : [];
    const local = seg[key] || [];
    const refs = key === "refs" ? [...shared, ...local] : [...local, ...shared];
    const names = refs.map(ref => mediaName(ref));
    return [...new Set(names.filter(Boolean))].slice(0, key === "refs" ? 9 : 3);
}

function segmentImages(common, seg) {
    return segmentRefs(common, seg, "refs");
}

function segmentCaption(common, seg, mode, pinsConnected) {
    const parts = [MODE_SHORT[mode]];
    if (mode === "t2v") {
        if (seg.prompt) parts.push(String(seg.prompt).slice(0, 24));
    } else if (mode === "i2v") {
        if (mediaName(seg.firstFrame)) parts.push("FF");
        if (mediaName(seg.lastFrame)) parts.push("LF");
    } else {
        const np = segmentImages(common, seg).length;
        const nv = segmentRefs(common, seg, "refVideos").length;
        const na = segmentRefs(common, seg, "refAudios").length;
        parts.push(`P${np} V${nv} A${na}`);
        if (seg.swapEnabled && !pinsConnected) parts.push("Swap");
    }
    return parts.join(" · ");
}

function element(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text != null) el.textContent = text;
    if (tag === "button") el.type = "button";
    return el;
}

// Keep existing cables when loading an older graph. New directors only need the normal media inputs.
function removeUnusedLegacyInput(node) {
    const index = node.inputs?.findIndex(port => port.name === "refmods" && port.link == null);
    if (index >= 0) node.removeInput?.(index);
}

// Strip retired inline controls on load so old examples also save as ordinary references.
// Explicit swap settings and external pins_cfg connections remain independent.
function removeRetiredControls(state) {
    const nested = state.batchWorkspaces?.r2v?.segments;
    const groups = Array.isArray(nested) ? [...state.segments, ...nested] : state.segments;
    let changed = false;
    for (const seg of groups) {
        if (!seg || typeof seg !== "object") continue;
        const keys = seg.swapEnabled ? ["refMods", "framePins"] : ["refMods", "framePins", "keyframeUntil", "pins"];
        for (const key of keys) {
            if (!Object.hasOwn(seg, key)) continue;
            delete seg[key];
            changed = true;
        }
    }
    return changed;
}

function attachDirectorUI(node) {
    if (!node || node._telaProDomWidget) return;
    ensureStyles();

    const timelineWidget = (node.widgets || []).find((w) => w.name === "timeline_data");
    // Keep the original widget slot so old workflows still restore width, seed and timeline by index.
    const legacyTaskWidget = (node.widgets || []).find((w) => w.name === "task_type");
    const fpsWidget = (node.widgets || []).find((w) => w.name === "frame_rate");
    if (!timelineWidget) return;
    hideTimelineWidget(legacyTaskWidget);
    hideTimelineWidget(timelineWidget);
    hideTimelineWidget(fpsWidget);

    const container = document.createElement("div");
    container.className = "tp-wrap";
    const runtimeLabel = node._telaRuntimeLabel = document.createElement("span");
    runtimeLabel.textContent = "Tela …";
    updateRuntimeLabel(runtimeLabel);

    // Migrate missing types and the 0.3.8 "inherit" option once, including disabled groups.
    let _lastSeenTlVal = "";
    const readTimeline = (raw, persist = true) => {
        const parsed = parseState(raw);
        _lastSeenTlVal = String(raw || "");
        const fallback = normalizeMode(legacyTaskWidget?.value, "ref2v");
        let changed = removeRetiredControls(parsed);
        for (const seg of parsed.segments) {
            const task = segmentMode(seg, fallback);
            if (seg.taskType !== task) {
                seg.taskType = task;
                changed = true;
            }
        }
        if (changed && persist) {
            _lastSeenTlVal = JSON.stringify(parsed);
            node._telaProInternalWrite = true;
            try { timelineWidget.value = _lastSeenTlVal; }
            finally { node._telaProInternalWrite = false; }
        }
        return parsed;
    };
    let state = readTimeline(timelineWidget.value);
    let selectedIdx = 0;

    const getFps = () => Math.max(1, Number(state.frameRate ?? fpsWidget?.value ?? 24) || 24);
    // loadApiJson may assign timeline_data before task_type. Wait until the import
    // has set both widgets before writing the migrated types back to the graph.
    const loadExternalTimeline = (raw) => {
        state = readTimeline(raw, false);
        renderUI();
        Promise.resolve().then(() => {
            if (timelineWidget.value !== raw) return;
            const migrated = readTimeline(raw);
            if (timelineWidget.value !== raw) {
                state = migrated;
                renderUI();
            }
        });
    };
    // Keep state synced whenever external callers (like app.loadApiJson) write timelineWidget.value or callback directly
    const origTlCb = timelineWidget.callback;
    timelineWidget.callback = function (v) {
        const res = origTlCb ? origTlCb.apply(this, arguments) : undefined;
        if (!node._telaProInternalWrite && typeof v === "string" && v.trim()) {
            loadExternalTimeline(v);
        }
        return res;
    };
    if (!timelineWidget._telaProValHooked) {
        const desc = Object.getOwnPropertyDescriptor(timelineWidget, "value") ||
            Object.getOwnPropertyDescriptor(Object.getPrototypeOf(timelineWidget), "value");
        if (desc && desc.get && desc.set && desc.configurable) {
            timelineWidget._telaProValHooked = true;
            Object.defineProperty(timelineWidget, "value", {
                configurable: true,
                enumerable: desc.enumerable,
                get() { return desc.get.call(this); },
                set(v) {
                    desc.set.call(this, v);
                    if (!node._telaProInternalWrite && typeof v === "string" && v.trim()) {
                        loadExternalTimeline(v);
                    }
                },
            });
        }
    }
    const syncToWidget = () => {
        const fpsVal = getFps();
        state.frameRate = fpsVal;
        const workspace = state.batchWorkspaces?.r2v;
        if (workspace?.globalCommon && Object.keys(workspace.globalCommon).length) {
            workspace.globalCommon = state.global;
        }
        node._telaProInternalWrite = true;
        try {
            if (fpsWidget) fpsWidget.value = fpsVal;
            timelineWidget.value = JSON.stringify(state);
            _lastSeenTlVal = String(timelineWidget.value || "");
        } finally {
            node._telaProInternalWrite = false;
        }
        node.setDirtyCanvas?.(true, true);
    };
    const isShotGroupsConnected = () => Boolean((node.inputs || []).find((i) => i.name === "shot_groups")?.link != null);
    const isPinsConnected = () => Boolean((node.inputs || []).find((i) => i.name === "pins_cfg")?.link != null);

    let domWidget = null;
    const measureAndFit = () => {
        let exactH = 22;
        const kids = [...container.children];
        for (const el of kids) exactH += el.offsetHeight;
        if (kids.length > 1) exactH += (kids.length - 1) * 8;
        const contentH = Math.max(300, exactH);
        container.style.setProperty("--comfy-widget-min-height", `${contentH}px`);
        container.style.minHeight = `${contentH}px`;
        container.style.height = "auto";
        if (domWidget) {
            domWidget.computeLayoutSize = () => ({ minHeight: contentH, maxHeight: contentH, minWidth: 0 });
            if (domWidget.options) {
                domWidget.options.getMinHeight = () => contentH;
                domWidget.options.getMaxHeight = () => contentH;
            }
        }
        if (node.computeSize) {
            node.setSize?.([Math.max(node.size?.[0] || 800, 800), node.computeSize()[1]]);
            node.setDirtyCanvas?.(true, true);
        }
    };

    const renderUI = () => {
        hideTimelineWidget(timelineWidget);
        hideTimelineWidget(fpsWidget);
        if (selectedIdx >= state.segments.length) selectedIdx = Math.max(0, state.segments.length - 1);
        const t = I18N[state.lang === "en" ? "en" : "zh"];
        const wired = isShotGroupsConnected();
        const modes = state.segments.map(seg => seg.taskType);
        const mode = modes[selectedIdx];
        const modeLabels = { t2v: t.modeT2V, i2v: t.modeI2V, ref2v: t.modeRef2V };
        const previousScroll = container.querySelector(".tp-track")?.scrollLeft || 0;
        container.classList.toggle("wired-disabled", wired);
        container.innerHTML = "";

        if (wired) {
            const banner = document.createElement("div");
            banner.className = "tp-banner";
            banner.textContent = t.wiredBanner;
            container.appendChild(banner);
        }

        // 1. Toolbar (Add / Delete / Summary + EN/ZH toggle)
        const toolbar = document.createElement("div");
        toolbar.className = "tp-toolbar";
        const leftBar = document.createElement("div");
        leftBar.className = "tp-toolbar-left";

        const addBtn = document.createElement("button");
        addBtn.type = "button";
        addBtn.className = "tp-btn primary";
        addBtn.textContent = t.addSeg;
        addBtn.onclick = () => {
            state.segments.push(defaultSegment(mode));
            selectedIdx = state.segments.length - 1;
            syncToWidget();
            renderUI();
        };

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "tp-btn danger";
        delBtn.textContent = t.delSeg;
        delBtn.disabled = state.segments.length <= 1;
        delBtn.onclick = () => {
            if (state.segments.length <= 1) return;
            state.segments.splice(selectedIdx, 1);
            selectedIdx = Math.max(0, selectedIdx - 1);
            syncToWidget();
            renderUI();
        };

        const fps = getFps();
        const enabledSegs = state.segments.filter((s) => s.enabled !== false);
        const totalSec = enabledSegs.reduce((acc, s) => acc + Math.max(0.1, Number(s.seconds ?? 3.0)), 0);
        const totalFrames = enabledSegs.reduce((acc, s) => acc + calcFramesFromSeconds(s.seconds ?? 3.0, fps), 0);
        const activeModes = modes.filter((_, i) => state.segments[i].enabled !== false);
        const modeLabel = new Set(activeModes).size > 1 ? t.mixed : modeLabels[activeModes[0] || mode];
        const badge = document.createElement("span");
        badge.className = "tp-badge";
        badge.textContent = `${modeLabel} · ${enabledSegs.length}/${state.segments.length} · ${totalSec.toFixed(1)}s · ${fps}fps`;
        leftBar.append(element("span", "tp-version", "Pro 0.3.11"), addBtn, delBtn, badge);

        const rightBar = document.createElement("div");
        rightBar.className = "tp-toolbar-right";

        const fpsLbl = document.createElement("label");
        fpsLbl.style.cssText = "display:flex;align-items:center;gap:4px;font-size:11px;color:#b7c0d0;";
        fpsLbl.textContent = t.fpsLbl + ":";
        fpsLbl.title = state.lang === "en"
            ? "Output frame rate (FPS). Controls segment seconds-to-frames math and SaveVideo fps."
            : "输出帧率 (FPS)：决定下方每段秒数换算帧数以及导出视频帧率（默认 24）。";
        const fpsInp = document.createElement("input");
        fpsInp.type = "number";
        fpsInp.step = "0.5";
        fpsInp.min = "1";
        fpsInp.max = "120";
        fpsInp.className = "tp-input";
        fpsInp.style.width = "54px";
        fpsInp.value = String(fps);
        fpsInp.oninput = () => {
            const v = parseFloat(fpsInp.value);
            if (!Number.isFinite(v) || v < 1) return;
            state.frameRate = Math.min(120, Math.round(v * 10) / 10);
            syncToWidget();
        };
        fpsInp.onchange = () => {
            const v = parseFloat(fpsInp.value);
            state.frameRate = Number.isFinite(v) && v >= 1 ? Math.min(120, Math.round(v * 10) / 10) : 24;
            syncToWidget();
            renderUI();
        };
        fpsLbl.appendChild(fpsInp);

        const langBtn = document.createElement("button");
        langBtn.type = "button";
        langBtn.className = "tp-btn";
        langBtn.textContent = t.langBtn;
        langBtn.onclick = () => {
            state.lang = state.lang === "en" ? "zh" : "en";
            syncToWidget();
            renderUI();
        };
        rightBar.append(fpsLbl, langBtn);
        toolbar.append(leftBar, rightBar);
        container.appendChild(toolbar);

        // 2. Visual Timeline Bar
        const bar = document.createElement("div");
        bar.className = "tp-timeline-bar";
        const ruler = document.createElement("div");
        ruler.className = "tp-ruler";
        const rulerMax = Math.max(0.5, totalSec);
        ruler.innerHTML = `<span>0s</span><span>${(rulerMax * 0.25).toFixed(1)}s</span><span>${(rulerMax * 0.5).toFixed(1)}s</span><span>${(rulerMax * 0.75).toFixed(1)}s</span><span>${rulerMax.toFixed(1)}s</span>`;

        const track = document.createElement("div");
        track.className = "tp-track";
        state.segments.forEach((seg, idx) => {
            const sec = Math.max(0.1, Number(seg.seconds ?? 3.0));
            const blk = document.createElement("div");
            blk.className = "tp-seg-block" + (idx === selectedIdx ? " selected" : "");
            blk.style.flex = String(Math.max(10, Math.round(sec * 10)));
            blk.style.background = seg.enabled === false ? "#272b33" : SEG_COLORS[idx % SEG_COLORS.length];
            blk.style.opacity = seg.enabled === false ? "0.45" : "1";
            blk.onclick = () => { selectedIdx = idx; renderUI(); };

            const top = document.createElement("div");
            top.className = "tp-seg-block-top";
            top.textContent = `#${idx + 1} · ${sec.toFixed(1)}s`;
            const sub = document.createElement("div");
            sub.className = "tp-seg-block-sub";
            sub.textContent = segmentCaption(state.global, seg, modes[idx], isPinsConnected());
            blk.title = `${top.textContent} · ${sub.textContent}`;
            blk.append(top, sub);
            track.appendChild(blk);
        });
        bar.append(ruler, track);
        container.appendChild(bar);

        // 3. The common prompt applies to all segments. Only Ref2V consumes common media.
        const hasRef = modes.includes("ref2v");
        if (hasRef || state.global.commonEnabled) {
            const common = state.global;
            const cBox = document.createElement("div");
            cBox.className = "tp-common-box";
            const cHead = document.createElement("div");
            cHead.className = "tp-common-head";
            const cTitle = document.createElement("span");
            cTitle.className = "tp-common-title";
            cTitle.textContent = common.commonEnabled ? t.commonOn : t.commonOff;

            const cToggle = document.createElement("button");
            cToggle.type = "button";
            cToggle.className = "tp-btn" + (common.commonEnabled ? " primary" : "");
            cToggle.textContent = common.commonEnabled ? t.disableCommon : t.enableCommon;
            const syncCommonImages = () => {
                syncToWidget();
                renderUI();
            };
            cToggle.onclick = () => { common.commonEnabled = !common.commonEnabled; syncCommonImages(); };
            cHead.append(cTitle, cToggle);
            cBox.appendChild(cHead);

            if (common.commonEnabled) {
                const cGrid = document.createElement("div");
                if (hasRef) {
                    cGrid.className = "tp-grid-2";
                    const cSlots = document.createElement("div");
                    cSlots.className = "tp-media-sec";
                    cSlots.innerHTML = `<div class="tp-media-sec-title"><span>${t.commonMedia}</span></div>`;
                    const cRow = document.createElement("div");
                    cRow.className = "tp-slots";
                    common.refs = common.refs || [];
                    common.refVideos = common.refVideos || [];
                    common.refAudios = common.refAudios || [];
                    cRow.appendChild(makeSlot(t.commonPic, common.refs[0] || "", "image", t, (v) => { common.refs = v ? [v] : []; syncCommonImages(); }));
                    cRow.appendChild(makeSlot(t.commonVid, common.refVideos[0] || "", "video", t, (v) => { common.refVideos = v ? [v] : []; syncToWidget(); renderUI(); }));
                    cRow.appendChild(makeSlot(t.commonAud, common.refAudios[0] || "", "audio", t, (v) => { common.refAudios = v ? [v] : []; syncToWidget(); renderUI(); }));
                    cSlots.appendChild(cRow);
                    cGrid.appendChild(cSlots);
                }

                const cPrompt = document.createElement("textarea");
                cPrompt.className = "tp-textarea";
                cPrompt.style.minHeight = "78px";
                cPrompt.placeholder = t.commonPromptPh;
                cPrompt.value = common.prompt || "";
                cPrompt.oninput = () => { common.prompt = cPrompt.value; syncToWidget(); };
                cGrid.appendChild(cPrompt);
                cBox.appendChild(cGrid);
            }
            container.appendChild(cBox);
        }

        // 4. Active Segment Card
        const seg = state.segments[selectedIdx];
        const card = document.createElement("div");
        card.className = "tp-card";
        const head = document.createElement("div");
        head.className = "tp-card-head";
        const hLeft = document.createElement("div");
        hLeft.className = "tp-row";

        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = seg.enabled !== false;
        chk.onchange = () => { seg.enabled = chk.checked; syncToWidget(); renderUI(); };

        const hLbl = document.createElement("strong");
        hLbl.style.color = "#8ee0b2";
        hLbl.textContent = t.segTitle(selectedIdx + 1);

        const taskLbl = element("label", "", t.taskLbl);
        taskLbl.title = t.taskHint;
        const taskSel = element("select", "tp-select tp-task-type");
        for (const [value, label] of Object.entries(modeLabels)) {
            const option = element("option", "", label);
            option.value = value;
            taskSel.appendChild(option);
        }
        taskSel.value = mode;
        taskSel.onchange = () => {
            seg.taskType = taskSel.value;
            syncToWidget();
            renderUI();
        };
        taskLbl.appendChild(taskSel);

        const secLbl = document.createElement("label");
        secLbl.textContent = t.durLbl + ":";
        secLbl.title = state.lang === "en"
            ? "Segment duration in seconds (supports decimals). Snapped to nearest 17n+5 frames."
            : "本段时长（秒，支持小数如 1.5）；右侧灰字显示自动对齐到 17n+5 网格后的实际帧数。";
        const secInp = document.createElement("input");
        secInp.type = "number";
        secInp.step = "0.1";
        secInp.min = "0.2";
        secInp.max = "600";
        secInp.className = "tp-input";
        secInp.style.width = "64px";
        secInp.value = String(seg.seconds ?? 3.0);
        const commitSec = () => {
            const v = parseFloat(secInp.value);
            if (!Number.isFinite(v) || v < 0.2) return;
            seg.seconds = Math.round(v * 100) / 100;
            syncToWidget();
        };
        secInp.oninput = () => {
            commitSec();
            const fNow = calcFramesFromSeconds(seg.seconds ?? 3.0, fps);
            fHint.textContent = t.framesBadge(fNow);
        };
        secInp.onchange = () => {
            commitSec();
            renderUI();
        };
        secLbl.appendChild(secInp);

        const fHint = document.createElement("span");
        fHint.style.cssText = "font-size:11px;color:#8c96a8;";
        fHint.textContent = t.framesBadge(calcFramesFromSeconds(seg.seconds ?? 3.0, fps));

        const audLbl = document.createElement("label");
        audLbl.textContent = t.audioLbl + ":";
        audLbl.title = state.lang === "en"
            ? "generate: synthesize audio; forced: keep reference video/audio soundtrack verbatim; none: mute."
            : "声音模式：生成=AI生成配音/音效；原声=保留参考视频或单条音频的原声；静音=不出声音。";
        const audSel = document.createElement("select");
        audSel.className = "tp-select";
        for (const [val, txt] of [["generate", t.audioGen], ["forced", t.audioForced], ["none", t.audioNone]]) {
            if (val === "forced" && mode !== "ref2v") continue;
            const o = document.createElement("option");
            o.value = val;
            o.textContent = txt;
            if ((seg.audioMode || "generate") === val) o.selected = true;
            audSel.appendChild(o);
        }
        audSel.onchange = () => {
            seg.audioMode = audSel.value;
            syncToWidget();
            renderUI();
        };
        audLbl.appendChild(audSel);

        hLeft.append(chk, hLbl, taskLbl, secLbl, fHint, audLbl);
        if (state.segments.slice(0, selectedIdx).some(s => s.enabled !== false)) {
            const label = element("label", "", t.linkPrevious);
            label.title = t.linkHint;
            const link = element("input");
            link.type = "checkbox";
            link.checked = seg.continuityFromPrev ?? seg.continuity ?? true;
            link.onchange = () => {
                delete seg.continuityFromPrev;
                seg.continuity = link.checked;
                syncToWidget();
            };
            label.prepend(link);
            hLeft.appendChild(label);
        }

        if (mode === "ref2v") {
            if (isPinsConnected()) {
                const extBadge = document.createElement("span");
                extBadge.style.cssText = "font-size:11px;color:#f4d37c;background:#2b2314;border:1px solid #6b5626;border-radius:4px;padding:2px 6px;";
                extBadge.textContent = t.swapControlledExt;
                hLeft.appendChild(extBadge);
            } else {
                const swapLbl = document.createElement("label");
                swapLbl.textContent = t.swapPinsLbl + ":";
                swapLbl.title = state.lang === "en"
                    ? "Use Viggle Remake with one guide video."
                    : "开启后使用 Viggle Remake，需要一路引导视频。";
                const swapSel = document.createElement("select");
                swapSel.className = "tp-select";
                for (const [val, txt] of [["off", t.swapOff], ["on", t.swapOn]]) {
                    const o = document.createElement("option");
                    o.value = val;
                    o.textContent = txt;
                    if ((seg.swapEnabled ? "on" : "off") === val) o.selected = true;
                    swapSel.appendChild(o);
                }
                swapSel.onchange = () => {
                    seg.swapEnabled = swapSel.value === "on";
                    syncToWidget();
                    renderUI();
                };
                swapLbl.appendChild(swapSel);
                hLeft.appendChild(swapLbl);

                if (seg.swapEnabled && seg.pins) {
                    const pinInp = document.createElement("input");
                    pinInp.type = "text";
                    pinInp.className = "tp-input";
                    pinInp.style.width = "88px";
                    pinInp.placeholder = t.pinsPh;
                    pinInp.value = seg.pins || "";
                    pinInp.onchange = () => { seg.pins = pinInp.value.trim(); syncToWidget(); renderUI(); };
                    hLeft.appendChild(pinInp);
                }
            }
        }

        head.appendChild(hLeft);
        card.appendChild(head);

        const ta = document.createElement("textarea");
        ta.className = "tp-textarea";
        ta.placeholder = t.promptPh;
        ta.value = seg.prompt || "";
        ta.oninput = () => {
            seg.prompt = ta.value;
            if (mode === "t2v") {
                const block = track.children[selectedIdx];
                block.lastElementChild.textContent = segmentCaption(state.global, seg, mode, isPinsConnected());
                block.title = `${block.firstElementChild.textContent} · ${block.lastElementChild.textContent}`;
            }
            syncToWidget();
        };

        if (mode === "t2v") {
            const t2vSec = document.createElement("div");
            t2vSec.className = "tp-media-sec";
            t2vSec.innerHTML = `<div class="tp-media-sec-title"><span>${t.promptTitle}</span><span>${t.promptHintT2V}</span></div>`;
            ta.style.minHeight = "110px";
            t2vSec.appendChild(ta);
            const hint = document.createElement("div");
            hint.style.cssText = "font-size:11px;color:#8c96a8;";
            hint.textContent = t.t2vHint;
            t2vSec.appendChild(hint);
            card.appendChild(t2vSec);
        } else {
            const body = document.createElement("div");
            body.className = "tp-grid-2";
            const leftCol = document.createElement("div");
            leftCol.style.cssText = "display:flex;flex-direction:column;gap:6px;";

            if (mode === "i2v") {
                const kfSec = document.createElement("div");
                kfSec.className = "tp-media-sec";
                kfSec.innerHTML = `<div class="tp-media-sec-title"><span>${t.kfTitle}</span></div>`;
                const kfGrid = document.createElement("div");
                kfGrid.className = "tp-slots-2";
                kfGrid.appendChild(makeSlot(t.firstFrame, seg.firstFrame || "", "image", t, (v) => { seg.firstFrame = v; syncToWidget(); renderUI(); }));
                kfGrid.appendChild(makeSlot(t.lastFrame, seg.lastFrame || "", "image", t, (v) => { seg.lastFrame = v; syncToWidget(); renderUI(); }));
                kfSec.appendChild(kfGrid);
                leftCol.appendChild(kfSec);
            } else {
                seg.refs = seg.refs || [];
                const filledPics = seg.refs.filter(ref => mediaName(ref)).length;
                const showCount = filledPics > 3 || seg._showAllPics ? Math.min(9, Math.max(6, filledPics + 1)) : 3;
                const imgSec = document.createElement("div");
                imgSec.className = "tp-media-sec";
                const imgHead = document.createElement("div");
                imgHead.className = "tp-media-sec-title";
                const imgTitle = document.createElement("span");
                imgTitle.innerHTML = t.refPics;
                const imgRight = document.createElement("span");
                imgRight.style.cssText = "display:flex;align-items:center;gap:6px;";
                const imgCnt = document.createElement("span");
                imgCnt.textContent = `${filledPics}/9`;
                imgRight.appendChild(imgCnt);
                if (showCount < 9) {
                    const moreBtn = document.createElement("button");
                    moreBtn.type = "button";
                    moreBtn.className = "tp-slot-mini";
                    moreBtn.textContent = "+";
                    moreBtn.title = t.morePics;
                    moreBtn.onclick = () => { seg._showAllPics = true; renderUI(); };
                    imgRight.appendChild(moreBtn);
                }
                imgHead.append(imgTitle, imgRight);
                imgSec.appendChild(imgHead);
                const imgGrid = document.createElement("div");
                imgGrid.className = "tp-slots";
                for (let i = 0; i < showCount; i++) {
                    imgGrid.appendChild(makeSlot(t.picSlot(i + 1), seg.refs[i] || "", "image", t, (v) => {
                        seg.refs[i] = v;
                        seg.refs = seg.refs.filter(Boolean);
                        syncToWidget();
                        renderUI();
                    }));
                }
                imgSec.appendChild(imgGrid);

                seg.refVideos = seg.refVideos || [];
                seg.refAudios = seg.refAudios || [];

                const vidSec = document.createElement("div");
                vidSec.className = "tp-media-sec";
                vidSec.innerHTML = `<div class="tp-media-sec-title"><span>${t.refVids}</span><span>${seg.refVideos.filter(ref => mediaName(ref)).length}/3</span></div>`;
                const vidGrid = document.createElement("div");
                vidGrid.className = "tp-slots";
                for (let i = 0; i < 3; i++) {
                    vidGrid.appendChild(makeSlot(t.vidSlot(i + 1), seg.refVideos[i] || "", "video", t, (v) => {
                        seg.refVideos[i] = v;
                        seg.refVideos = seg.refVideos.filter(Boolean);
                        syncToWidget();
                        renderUI();
                    }));
                }
                vidSec.appendChild(vidGrid);

                const audSec = document.createElement("div");
                audSec.className = "tp-media-sec";
                audSec.innerHTML = `<div class="tp-media-sec-title"><span>${t.refAuds}</span><span>${seg.refAudios.filter(ref => mediaName(ref)).length}/3</span></div>`;
                const audGrid = document.createElement("div");
                audGrid.className = "tp-slots";
                for (let i = 0; i < 3; i++) {
                    audGrid.appendChild(makeSlot(t.audSlot(i + 1), seg.refAudios[i] || "", "audio", t, (v) => {
                        seg.refAudios[i] = v;
                        seg.refAudios = seg.refAudios.filter(Boolean);
                        syncToWidget();
                        renderUI();
                    }));
                }
                audSec.appendChild(audGrid);
                leftCol.append(imgSec, vidSec, audSec);
            }

            const rightCol = document.createElement("div");
            rightCol.className = "tp-media-sec";
            const pTitle = document.createElement("div");
            pTitle.className = "tp-media-sec-title";
            pTitle.innerHTML = `<span>${t.promptTitle}</span><span>${mode === "i2v" ? t.promptHintI2V : t.promptHintR2V}</span>`;
            rightCol.append(pTitle, ta);
            body.append(leftCol, rightCol);
            card.appendChild(body);
        }

        container.appendChild(card);

        const statusBar = document.createElement("div");
        statusBar.className = "tp-status-bar";
        statusBar.append(t.statusReady(enabledSegs.length, totalSec, totalFrames, fps), runtimeLabel);
        container.appendChild(statusBar);

        requestAnimationFrame(() => {
            measureAndFit();
            track.scrollLeft = previousScroll;
            const active = track.children[selectedIdx];
            if (!active || track.scrollWidth <= track.clientWidth) return;
            const left = active.offsetLeft;
            const right = left + active.offsetWidth;
            if (left < track.scrollLeft) track.scrollLeft = left;
            else if (right > track.scrollLeft + track.clientWidth) track.scrollLeft = right - track.clientWidth;
        });
    };

    if (fpsWidget && !fpsWidget._telaProHooked) {
        fpsWidget._telaProHooked = true;
        const origFpsCb = fpsWidget.callback;
        fpsWidget.callback = function () {
            const out = origFpsCb ? origFpsCb.apply(this, arguments) : undefined;
            syncToWidget();
            renderUI();
            return out;
        };
    }

    domWidget = node.addDOMWidget("tela_pro_director_ui", "div", container, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 450,
        getMaxHeight: () => 450,
    });
    delete domWidget.computeSize;
    node._telaProDomWidget = domWidget;
    node._telaProReload = () => {
        state = readTimeline(timelineWidget.value);
        renderUI();
    };
    // Also detect loadApiJson writes even when widget.value was non-configurable (ComfyUI 1.61+ DOM widget getter/setter)
    const checkExternalReload = () => {
        const cur = String(timelineWidget.value || "");
        if (cur && cur !== _lastSeenTlVal && !node._telaProInternalWrite) {
            state = readTimeline(cur);
            renderUI();
        }
    };
    node._telaProRender = renderUI;
    node._telaProSync = syncToWidget;
    node._telaProCheckExternal = checkExternalReload;

    const onAdded = node.onAdded;
    node.onAdded = function () {
        const res = onAdded ? onAdded.apply(this, arguments) : undefined;
        requestAnimationFrame(() => {
            if (!app.configuringGraph) removeUnusedLegacyInput(node);
        });
        setTimeout(checkExternalReload, 50);
        setTimeout(checkExternalReload, 250);
        return res;
    };

    // Also flush any in-progress inputs right before queuePrompt serializes the graph
    if (app.queuePrompt && !app._telaProQueuePatched) {
        const origQueue = app.queuePrompt.bind(app);
        app.queuePrompt = function (...args) {
            const g = app.graph;
            for (const n of g?._nodes || g?.nodes || []) {
                n._telaProFlush?.();
            }
            return origQueue(...args);
        };
        app._telaProQueuePatched = true;
    }
    node._telaProFlush = () => {
        if (document.activeElement && container.contains(document.activeElement)) {
            document.activeElement.dispatchEvent(new Event("change"));
        }
        syncToWidget();
    };

    if (!timelineWidget.value || !String(timelineWidget.value).trim()) {
        syncToWidget();
    } else {
        state = readTimeline(timelineWidget.value);
    }
    renderUI();
    setTimeout(() => {
        if (timelineWidget.value && String(timelineWidget.value).trim()) {
            state = readTimeline(timelineWidget.value);
            renderUI();
        }
        measureAndFit();
    }, 120);
}

app.registerExtension({
    name: "TelaDirectorPro.UI",
    setup() {
        api.addEventListener("reconnected", refreshRuntimeLabels);
    },
    async afterConfigureGraph() {
        const g = app.graph;
        for (const n of g?._nodes || g?.nodes || []) {
            if (n?.comfyClass === "TelaProDirector" || n?.type === "TelaProDirector") {
                removeUnusedLegacyInput(n);
                attachDirectorUI(n);
                n._telaProReload?.();
            }
        }
    },
    async loadedGraphNode(node) {
        if (node?.comfyClass === "TelaProDirector" || node?.type === "TelaProDirector") {
            attachDirectorUI(node);
            node._telaProReload?.();
        }
    },
    async nodeCreated(node) {
        if (node?.comfyClass === "TelaProDirector" || node?.type === "TelaProDirector") {
            attachDirectorUI(node);
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "TelaProCheckRuntime") {
            const previous = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                const result = previous?.apply(this, arguments);
                refreshRuntimeLabels();
                if (!message?.text?.length || !this.addDOMWidget) return result;
                if (!this._telaRuntimeStatus) {
                    const status = document.createElement("textarea");
                    status.readOnly = true;
                    status.setAttribute("aria-label", "Tela runtime status");
                    status.style.cssText = "width:100%;height:100%;resize:none;box-sizing:border-box;padding:8px;" +
                        "font:12px/1.5 monospace;color:var(--input-text,#ddd);background:var(--comfy-input-bg,#222)";
                    this.addDOMWidget("tela_runtime_status", "textarea", status, {
                        serialize: false, getMinHeight: () => 132, getMaxHeight: () => 132,
                    });
                    this._telaRuntimeStatus = status;
                    this.setSize?.([Math.max(this.size[0], 360), Math.max(this.size[1], this.computeSize()[1])]);
                }
                this._telaRuntimeStatus.value = message.text.join("\n").replaceAll(" | ", "\n");
                return result;
            };
            return;
        }
        if (nodeData.name !== "TelaProDirector") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;
            attachDirectorUI(this);
            return r;
        };

        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const out = onConnectionsChange ? onConnectionsChange.apply(this, arguments) : undefined;
            attachDirectorUI(this);
            this._telaProRender?.();
            return out;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const out = onConfigure ? onConfigure.apply(this, arguments) : undefined;
            attachDirectorUI(this);
            this._telaProReload?.();
            return out;
        };
    },
});
