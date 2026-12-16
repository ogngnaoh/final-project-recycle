const get = id => document.getElementById(id);

const video = get("camera");
const canvas = get("canvas");
const startButton = get("start-camera");
const scanButton = get("scan-button");
const statusMessage = get("status");
const recycleButton = get("recycle-button");
const repurposeButton = get("repurpose-button");

let crafts = [];
let craftIndex = 0;
let scanId = null;

function disableActions(disabled) {
    recycleButton.disabled = disabled;
    repurposeButton.disabled = disabled;
}

// Start camera
startButton.addEventListener("click", async () => {
    try {
        video.srcObject = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });

        await video.play();
        scanButton.disabled = false;
        startButton.disabled = true;
        statusMessage.textContent = "";
    } catch {
        statusMessage.textContent = "Unable to access camera.";
    }
});

// Capture and classify image
scanButton.addEventListener("click", () => {
    scanButton.disabled = true;
    disableActions(true);
    get("results").hidden = true;
    scanId = null;
    statusMessage.textContent = "Scanning...";

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    canvas.toBlob(async blob => {
        try {
            if (!blob) {
                throw new Error("Unable to capture image.");
            }

            const formData = new FormData();
            formData.append("image", blob, "capture.jpg");

            const response = await fetch("/results", {
                method: "POST",
                body: formData
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error?.message || result.error || "Scan failed.");
            }

            if (result.status === "uncertain") {
                statusMessage.textContent =
                    "Unable to identify item. Try again with a plain background.";
                return;
            }

            scanId = result.scan_id;
            displayResults(result);
            disableActions(!scanId);
            statusMessage.textContent = "Scan complete!";
        } catch (error) {
            statusMessage.textContent = error.message;
        } finally {
            scanButton.disabled = false;
        }
    }, "image/jpeg");
});

// Display recommendations
function displayResults(result) {
    get("item-name").textContent = result.item;
    get("material").textContent = "Material: " + result.material;
    get("confidence").textContent =
        "Confidence: " + Math.round(result.confidence * 100) + "%";
    get("bin").textContent = result.disposal.bin;
    get("instructions").textContent = result.disposal.instructions;

    crafts = result.crafts || [];
    craftIndex = 0;
    displayCraft();
    get("results").hidden = false;
}

// Display and navigate craft ideas
function displayCraft() {
    const craft = crafts[craftIndex];

    get("craft-title").textContent = craft?.title || "No craft ideas available";
    get("craft-description").textContent = craft?.description || "";
    get("craft-count").textContent =
        crafts.length ? `${craftIndex + 1} of ${crafts.length}` : "0 of 0";
}

function changeCraft(direction) {
    if (crafts.length) {
        craftIndex = (craftIndex + direction + crafts.length) % crafts.length;
        displayCraft();
    }
}

get("next-craft").addEventListener("click", () => changeCraft(1));
get("previous-craft").addEventListener("click", () => changeCraft(-1));

// Record recycling or repurposing action
async function recordAction(action) {
    if (!scanId) return;

    disableActions(true);
    scanButton.disabled = true;

    try {
        const response = await fetch(`/scans/${scanId}/action`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error?.message || result.error || "Unable to save action.");
        }

        statusMessage.textContent = action + " successfully!";
    } catch (error) {
        statusMessage.textContent = error.message;
        disableActions(false);
    } finally {
        scanButton.disabled = false;
    }
}

recycleButton.addEventListener("click", () => recordAction("Recycled"));
repurposeButton.addEventListener("click", () => recordAction("Repurposed"));