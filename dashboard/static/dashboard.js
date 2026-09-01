let selectedTrackId = "AUTO";
let latestPeople = [];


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

    const occupancy = Math.round(
        (zoneData.occupancy ?? 0) * 100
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
    // ACTIVE TRACK IDs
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
        nav.start_node ?? "--"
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
            nav.path.join(
                " → "
            )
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

        // When backend has reset to AUTO
        // because the video restarted, frontend should
        // also return to AUTO if the old manual ID vanished.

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
// START LIVE DASHBOARD
// ============================================================

// Update text/status information every 500 ms.
setInterval(
    refreshDashboard,
    500
);


// Initial dashboard update.
refreshDashboard();