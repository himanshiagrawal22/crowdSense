let selectedTrackId = "AUTO";
let latestPeople = [];


// ============================================================
// INPUT SOURCE STATE
// ============================================================

let sourceSwitchBusy = false;


// ============================================================
// INPUT SOURCE ELEMENTS
// ============================================================

function getSourceElements() {

    return {
        cameraButton:
            document.getElementById("camera-source-btn"),

        videoButton:
            document.getElementById("video-source-btn"),

        videoInput:
            document.getElementById("video-upload-input"),

        status:
            document.getElementById("input-source-status"),

        statusDot:
            document.getElementById("input-source-status-dot"),

        uploadProgress:
            document.getElementById("source-upload-progress"),

        sourceBadge:
            document.getElementById("video-source-badge"),

        liveVideo:
            document.getElementById("live-video")
    };
}


// ============================================================
// SOURCE BUTTON BUSY STATE
// ============================================================

function setSourceControlsBusy(busy) {

    sourceSwitchBusy = busy;

    const elements = getSourceElements();

    if (elements.cameraButton) {
        elements.cameraButton.disabled = busy;
    }

    if (elements.videoButton) {
        elements.videoButton.disabled = busy;
    }
}


// ============================================================
// UPDATE INPUT SOURCE UI
// ============================================================

function updateInputSourceUI(mode, inputName = null) {

    if (sourceSwitchBusy) {
        return;
    }

    const elements = getSourceElements();

    const normalizedMode =
        String(mode || "CAMERA").toUpperCase();

    if (elements.cameraButton) {
        elements.cameraButton.classList.toggle(
            "active",
            normalizedMode === "CAMERA"
        );
    }

    if (elements.videoButton) {
        elements.videoButton.classList.toggle(
            "active",
            normalizedMode === "VIDEO"
        );
    }

    let displayText = "LIVE CAMERA";

    if (normalizedMode === "VIDEO") {
        displayText =
            inputName
                ? `VIDEO: ${inputName}`
                : "UPLOADED VIDEO";
    }

    if (elements.status) {
        elements.status.textContent = displayText;
    }

    if (elements.sourceBadge) {
        elements.sourceBadge.textContent = displayText;
    }
}


// ============================================================
// REFRESH MJPEG STREAM
// ============================================================

function refreshVideoFeed() {

    const elements = getSourceElements();

    if (!elements.liveVideo) {
        return;
    }

    elements.liveVideo.src =
        `/video_feed?t=${Date.now()}`;
}


// ============================================================
// RESET FRONTEND PERSON SELECTION
// ============================================================

function resetFrontendSelection() {

    selectedTrackId = "AUTO";

    const selector =
        document.getElementById("person-selector");

    if (selector) {
        selector.value = "AUTO";
    }
}


// ============================================================
// SWITCH TO LIVE CAMERA
// ============================================================

async function switchToCamera() {

    if (sourceSwitchBusy) {
        return;
    }

    const elements = getSourceElements();

    try {

        setSourceControlsBusy(true);

        if (elements.status) {
            elements.status.textContent =
                "SWITCHING TO LIVE CAMERA...";
        }

        if (elements.sourceBadge) {
            elements.sourceBadge.textContent =
                "SWITCHING...";
        }

        const response = await fetch(
            "/api/set_input",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    mode: "CAMERA"
                })
            }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.error ||
                "Could not switch to live camera."
            );
        }

        resetFrontendSelection();
        refreshVideoFeed();

        console.log(
            "[CrowdSense] Input source -> CAMERA"
        );

    } catch (error) {

        console.error(
            "[CrowdSense] Camera switch failed:",
            error
        );

        if (elements.status) {
            elements.status.textContent =
                "CAMERA SWITCH FAILED";
        }

        if (elements.sourceBadge) {
            elements.sourceBadge.textContent =
                "SOURCE ERROR";
        }

    } finally {

        setSourceControlsBusy(false);
        await refreshDashboard();
    }
}


// ============================================================
// OPEN VIDEO FILE PICKER
// ============================================================

function chooseVideoFile() {

    if (sourceSwitchBusy) {
        return;
    }

    const elements = getSourceElements();

    if (elements.videoInput) {
        elements.videoInput.click();
    }
}


// ============================================================
// UPLOAD VIDEO
// ============================================================

async function uploadVideo(file) {

    if (!file || sourceSwitchBusy) {
        return;
    }

    const elements = getSourceElements();

    const formData = new FormData();

    formData.append(
        "video",
        file
    );

    try {

        setSourceControlsBusy(true);

        if (elements.uploadProgress) {
            elements.uploadProgress.classList.add(
                "visible"
            );
        }

        if (elements.status) {
            elements.status.textContent =
                "UPLOADING VIDEO...";
        }

        if (elements.sourceBadge) {
            elements.sourceBadge.textContent =
                "UPLOADING...";
        }

        const response = await fetch(
            "/api/upload_video",
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.error ||
                "Video upload failed."
            );
        }

        resetFrontendSelection();
        refreshVideoFeed();

        console.log(
            "[CrowdSense] Input source -> VIDEO:",
            data.input_name
        );

    } catch (error) {

        console.error(
            "[CrowdSense] Video upload failed:",
            error
        );

        if (elements.status) {
            elements.status.textContent =
                "VIDEO UPLOAD FAILED";
        }

        if (elements.sourceBadge) {
            elements.sourceBadge.textContent =
                "SOURCE ERROR";
        }

    } finally {

        if (elements.uploadProgress) {
            elements.uploadProgress.classList.remove(
                "visible"
            );
        }

        if (elements.videoInput) {
            elements.videoInput.value = "";
        }

        setSourceControlsBusy(false);
        await refreshDashboard();
    }
}



// ============================================================
// BASIC HELPERS
// ============================================================

function setText(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}


// ============================================================
// ZONE CARD STYLE
// ============================================================

function setZoneCardClass(prefix, risk) {
    const card = document.getElementById(`${prefix}-card`);

    if (!card) {
        return;
    }

    card.classList.remove(
        "low",
        "medium",
        "high"
    );

    const normalized = (risk || "LOW").toLowerCase();

    if (
        normalized === "low" ||
        normalized === "medium" ||
        normalized === "high"
    ) {
        card.classList.add(normalized);
    } else {
        card.classList.add("low");
    }
}


// ============================================================
// UPDATE ZONE CARD
// ============================================================

function updateZone(prefix, zoneData) {
    if (!zoneData) {
        return;
    }

    const count = zoneData.count ?? 0;

    const risk = (
        zoneData.risk ?? "LOW"
    ).toUpperCase();

    const rawOccupancy = Math.round(
        (zoneData.occupancy ?? 0) * 100
    );

    const occupancy = Math.min(
        Math.max(rawOccupancy, 0),
        100
    );

    setText(
        `${prefix}-count`,
        count
    );

    setText(
        `${prefix}-risk`,
        `${risk} Risk`
    );

    setText(
        `${prefix}-occupancy`,
        `${occupancy}%`
    );

    const progress =
        document.getElementById(
            `${prefix}-progress`
        );

    if (progress) {
        const safeValue = Math.min(
            Math.max(occupancy, 0),
            100
        );

        progress.style.width =
            `${safeValue}%`;
    }

    setZoneCardClass(
        prefix,
        risk
    );
}


// ============================================================
// PERSON RISK STYLE
// ============================================================

function updatePersonRiskStyle(risk) {
    const element =
        document.getElementById(
            "person-risk"
        );

    if (!element) {
        return;
    }

    element.classList.remove(
        "text-low",
        "text-medium",
        "text-high"
    );

    if (risk === "LOW") {
        element.classList.add(
            "text-low"
        );
    }

    else if (risk === "MEDIUM") {
        element.classList.add(
            "text-medium"
        );
    }

    else if (risk === "HIGH") {
        element.classList.add(
            "text-high"
        );
    }
}


// ============================================================
// SELECTED PERSON PANEL
// ============================================================

function updateSelectedPerson(person) {
    if (!person) {
        setText(
            "person-id",
            "ID #--"
        );

        setText(
            "current-zone",
            "--"
        );

        setText(
            "movement",
            "--"
        );

        setText(
            "target-zone",
            "--"
        );

        setText(
            "person-risk",
            "--"
        );

        setText(
            "safe-direction",
            "--"
        );

        setText(
            "safe-zone",
            "--"
        );

        setText(
            "direction-arrow",
            "•"
        );

        updatePersonRiskStyle(null);

        return;
    }

    setText(
        "person-id",
        `ID #${person.track_id}`
    );

    setText(
        "current-zone",
        person.current_zone ?? "--"
    );

    setText(
        "movement",
        person.direction ?? "--"
    );

    setText(
        "target-zone",
        person.target_zone ?? "--"
    );

    setText(
        "person-risk",
        person.risk ?? "--"
    );

    setText(
        "safe-zone",
        person.safe_zone ?? "--"
    );

    updatePersonRiskStyle(
        person.risk
    );

    let directionText = "--";
    let arrow = "•";

    switch (person.safe_direction) {

        case "Left":
            directionText =
                "← MOVE LEFT";
            arrow = "←";
            break;

        case "Right":
            directionText =
                "MOVE RIGHT →";
            arrow = "→";
            break;

        case "Up":
            directionText =
                "MOVE UP ↑";
            arrow = "↑";
            break;

        case "Down":
            directionText =
                "MOVE DOWN ↓";
            arrow = "↓";
            break;

        case "Stay":
            directionText =
                "STAY";
            arrow = "•";
            break;

        case "Stop":
            directionText =
                "STOP";
            arrow = "■";
            break;

        case "UNKNOWN":
            directionText =
                "UNKNOWN";
            arrow = "?";
            break;

        default:
            directionText =
                person.safe_direction ?? "--";

            arrow = "•";
    }

    setText(
        "safe-direction",
        directionText
    );

    setText(
        "direction-arrow",
        arrow
    );
}


// ============================================================
// PERSON SELECTOR DROPDOWN
// ============================================================

function updatePersonSelector(
    people,
    backendSelectedId
) {
    latestPeople = people || [];

    const selector =
        document.getElementById(
            "person-selector"
        );

    if (!selector) {
        return;
    }

    const currentValue =
        String(selectedTrackId);

    selector.innerHTML = "";

    // --------------------------------------------------------
    // AUTO OPTION
    // --------------------------------------------------------

    const autoOption =
        document.createElement(
            "option"
        );

    autoOption.value = "AUTO";

    autoOption.textContent =
        "AUTO - Highest Risk";

    selector.appendChild(
        autoOption
    );

    // --------------------------------------------------------
    // ACTIVE TRACK IDS
    // --------------------------------------------------------

    for (const person of latestPeople) {
        const option =
            document.createElement(
                "option"
            );

        option.value =
            String(
                person.track_id
            );

        option.textContent =
            `ID ${person.track_id} - ${person.risk}`;

        selector.appendChild(
            option
        );
    }

    // --------------------------------------------------------
    // CHECK IF CURRENT MANUAL TRACK STILL EXISTS
    // --------------------------------------------------------

    const manualStillVisible =
        latestPeople.some(
            person =>
                String(person.track_id)
                === String(currentValue)
        );

    if (currentValue === "AUTO") {
        selector.value = "AUTO";
        return;
    }

    if (manualStillVisible) {
        selector.value = currentValue;
        return;
    }

    // --------------------------------------------------------
    // CURRENT TRACK DISAPPEARED
    // TRY BACKEND SELECTION
    // --------------------------------------------------------

    const backendValue =
        String(
            backendSelectedId ?? "AUTO"
        );

    const backendStillVisible =
        latestPeople.some(
            person =>
                String(person.track_id)
                === backendValue
        );

    if (
        backendValue !== "AUTO" &&
        backendStillVisible
    ) {
        selectedTrackId =
            backendValue;

        selector.value =
            backendValue;
    }

    else {
        selectedTrackId =
            "AUTO";

        selector.value =
            "AUTO";
    }
}


// ============================================================
// MAP NODE CONFIGURATION
// ============================================================

const mapNodeIds = {
    "A": "map-node-a",
    "B": "map-node-b",
    "C": "map-node-c",
    "D": "map-node-d",
    "E": "map-node-e",
    "Exit": "map-node-exit"
};


// ============================================================
// USER-FRIENDLY VENUE NODE LABELS
// ============================================================

const mapNodeLabels = {
    "A": "Zone A",
    "B": "Zone B",
    "C": "Zone C",
    "D": "Alternate Corridor",
    "E": "Exit Junction",
    "Exit": "EXIT"
};


function getMapNodeLabel(nodeName) {
    return mapNodeLabels[nodeName] || nodeName || "--";
}


function getReadableRoute(path) {
    if (!Array.isArray(path) || path.length === 0) {
        return "Waiting...";
    }

    return path
        .map(nodeName => getMapNodeLabel(nodeName))
        .join(" → ");
}
// ============================================================
// SVG EDGE CONFIGURATION
//
// Same physical edge is used in both directions.
// ============================================================

const edgeIds = {

    "A-B":
        "edge-a-b",

    "B-A":
        "edge-a-b",


    "B-C":
        "edge-b-c",

    "C-B":
        "edge-b-c",


    "C-Exit":
        "edge-c-exit",

    "Exit-C":
        "edge-c-exit",


    "A-D":
        "edge-a-d",

    "D-A":
        "edge-a-d",


    "D-E":
        "edge-d-e",

    "E-D":
        "edge-d-e",


    "E-Exit":
        "edge-e-exit",

    "Exit-E":
        "edge-e-exit",


    "B-E":
        "edge-b-e",

    "E-B":
        "edge-b-e",


    "C-E":
        "edge-c-e",

    "E-C":
        "edge-c-e"
};


// ============================================================
// RESET VENUE MAP
// ============================================================

function resetMap() {

    // --------------------------------------------------------
    // RESET NODES
    // --------------------------------------------------------

    for (
        const nodeName
        in mapNodeIds
    ) {
        const node =
            document.getElementById(
                mapNodeIds[nodeName]
            );

        if (!node) {
            continue;
        }

        node.classList.remove(
            "route-active",
            "start",
            "goal"
        );
    }

    // --------------------------------------------------------
    // RESET SVG EDGES
    // --------------------------------------------------------

    const uniqueEdges =
        new Set(
            Object.values(
                edgeIds
            )
        );

    for (
        const edgeId
        of uniqueEdges
    ) {
        const edge =
            document.getElementById(
                edgeId
            );

        if (!edge) {
            continue;
        }

        edge.classList.remove(
            "route-active"
        );
    }
}


// ============================================================
// HIGHLIGHT A* ROUTE
// ============================================================

function highlightRoute(path) {

    resetMap();

    if (
        !Array.isArray(path) ||
        path.length === 0
    ) {
        return;
    }

    // --------------------------------------------------------
    // HIGHLIGHT ALL PATH NODES
    // --------------------------------------------------------

    for (
        const nodeName
        of path
    ) {
        const elementId =
            mapNodeIds[nodeName];

        if (!elementId) {
            continue;
        }

        const node =
            document.getElementById(
                elementId
            );

        if (node) {
            node.classList.add(
                "route-active"
            );
        }
    }

    // --------------------------------------------------------
    // START NODE
    // --------------------------------------------------------

    const startNodeName =
        path[0];

    const startNodeId =
        mapNodeIds[
            startNodeName
        ];

    if (startNodeId) {
        const startNode =
            document.getElementById(
                startNodeId
            );

        if (startNode) {
            startNode.classList.add(
                "start"
            );
        }
    }

    // --------------------------------------------------------
    // GOAL NODE
    // --------------------------------------------------------

    const goalNodeName =
        path[
            path.length - 1
        ];

    const goalNodeId =
        mapNodeIds[
            goalNodeName
        ];

    if (goalNodeId) {
        const goalNode =
            document.getElementById(
                goalNodeId
            );

        if (goalNode) {
            goalNode.classList.add(
                "goal"
            );
        }
    }

    // --------------------------------------------------------
    // HIGHLIGHT SVG EDGES
    // --------------------------------------------------------

    for (
        let i = 0;
        i < path.length - 1;
        i++
    ) {

        const currentNode =
            path[i];

        const nextNode =
            path[i + 1];

        const edgeKey =
            `${currentNode}-${nextNode}`;

        const edgeId =
            edgeIds[
                edgeKey
            ];

        if (!edgeId) {
            console.warn(
                `CrowdSense: no map edge configured for ${edgeKey}`
            );

            continue;
        }

        const edge =
            document.getElementById(
                edgeId
            );

        if (edge) {
            edge.classList.add(
                "route-active"
            );
        }
    }
}


// ============================================================
// UPDATE GLOBAL NAVIGATION PANEL
// ============================================================

function updateNavigation(nav) {

    if (!nav) {

        setText(
            "map-node",
            "--"
        );

        setText(
            "route-path",
            "Waiting..."
        );

        setText(
            "route-status-text",
            "--"
        );

        setText(
            "rerouting",
            "--"
        );

        resetMap();

        return;
    }


    // --------------------------------------------------------
    // CURRENT MAP NODE
    // --------------------------------------------------------

    setText(
        "map-node",
        getMapNodeLabel(nav.start_node)
    );


    // --------------------------------------------------------
    // ROUTE
    // --------------------------------------------------------

    if (
        Array.isArray(nav.path) &&
        nav.path.length > 0
    ) {

        setText(
            "route-path",
            getReadableRoute(nav.path)
        );

        setText(
            "route-status-text",
            "ACTIVE"
        );

        highlightRoute(
            nav.path
        );
    }

    else {

        setText(
            "route-path",
            "No route found"
        );

        setText(
            "route-status-text",
            "NO ROUTE"
        );

        resetMap();
    }


    // --------------------------------------------------------
    // REROUTING
    // --------------------------------------------------------

    setText(
        "rerouting",
        nav.rerouted
            ? "REROUTED"
            : "STABLE"
    );
}


// ============================================================
// SEND MANUAL/AUTO PERSON SELECTION TO FLASK
// ============================================================

async function sendPersonSelection(
    trackId
) {

    try {

        const response =
            await fetch(
                "/api/select_person",
                {
                    method:
                        "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify({
                            track_id:
                                trackId
                        })
                }
            );

        if (!response.ok) {
            console.error(
                "CrowdSense person selection request failed."
            );

            return;
        }

        const result =
            await response.json();

        selectedTrackId =
            String(
                result.selected_track_id
                ?? "AUTO"
            );

        await refreshDashboard();

    }

    catch (error) {
        console.error(
            "Could not change selected person:",
            error
        );
    }
}


// ============================================================
// FETCH LIVE DASHBOARD STATUS
// ============================================================

async function refreshDashboard() {

    try {

        const response =
            await fetch(
                "/api/status",
                {
                    cache:
                        "no-store"
                }
            );

        if (!response.ok) {
            console.error(
                "CrowdSense status API failed."
            );

            return;
        }

        const data =
            await response.json();


        // ====================================================
        // INPUT SOURCE
        // ====================================================

        updateInputSourceUI(
            data.input_mode,
            data.input_name
        );


        // ====================================================
        // ZONE DATA
        // ====================================================

        const zones =
            data.zones || {};

        updateZone(
            "zone-a",
            zones["Zone A"]
        );

        updateZone(
            "zone-b",
            zones["Zone B"]
        );

        updateZone(
            "zone-c",
            zones["Zone C"]
        );


        // ====================================================
        // PERSON SELECTOR
        // ====================================================

        const backendSelectedId =
            String(
                data.selected_track_id
                ?? "AUTO"
            );

        if (
            backendSelectedId === "AUTO" &&
            selectedTrackId !== "AUTO"
        ) {

            const selectedStillExists =
                (data.tracked_people || [])
                .some(
                    person =>
                        String(
                            person.track_id
                        )
                        === String(
                            selectedTrackId
                        )
                );

            if (!selectedStillExists) {
                selectedTrackId =
                    "AUTO";
            }
        }

        updatePersonSelector(
            data.tracked_people || [],
            backendSelectedId
        );


        // ====================================================
        // SELECTED PERSON
        // ====================================================

        updateSelectedPerson(
            data.selected_person
        );


        // ====================================================
        // GLOBAL CROWD-AWARE A* ROUTE
        // ====================================================

        updateNavigation(
            data.navigation
        );


        // ====================================================
        // PERFORMANCE
        // ====================================================

        setText(
            "fps",
            Number(
                data.fps ?? 0
            ).toFixed(2)
        );

        setText(
            "latency",
            `${Number(
                data.latency_ms ?? 0
            ).toFixed(1)} ms`
        );
    }

    catch (error) {
        console.error(
            "CrowdSense dashboard update failed:",
            error
        );
    }
}


// ============================================================
// PERSON SELECTOR EVENT
// ============================================================

document.addEventListener(
    "change",
    function(event) {

        if (
            event.target.id !==
            "person-selector"
        ) {
            return;
        }

        selectedTrackId =
            String(
                event.target.value
            );

        sendPersonSelection(
            selectedTrackId
        );
    }
);


// ============================================================
// INPUT SOURCE EVENT LISTENERS
// ============================================================

const cameraSourceButton =
    document.getElementById(
        "camera-source-btn"
    );

const videoSourceButton =
    document.getElementById(
        "video-source-btn"
    );

const videoUploadInput =
    document.getElementById(
        "video-upload-input"
    );


if (cameraSourceButton) {

    cameraSourceButton.addEventListener(
        "click",
        switchToCamera
    );
}


if (videoSourceButton) {

    videoSourceButton.addEventListener(
        "click",
        chooseVideoFile
    );
}


if (videoUploadInput) {

    videoUploadInput.addEventListener(
        "change",
        async (event) => {

            const files =
                event.target.files;

            if (
                !files ||
                files.length === 0
            ) {
                return;
            }

            await uploadVideo(
                files[0]
            );
        }
    );
}


// ============================================================
// START LIVE DASHBOARD
// ============================================================

// Update dashboard information every 500 ms.
setInterval(
    refreshDashboard,
    500
);


// Initial dashboard update.
refreshDashboard();