const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const startButton = document.getElementById("start-camera");
const scanButton = document.getElementById("scan-button");
const statusMessage = document.getElementById("status");

const cameraCard = document.getElementById("camera-card");
const confirmation = document.getElementById("confirmation");
const resultsSection = document.getElementById("results-section");

const prediction = document.getElementById("prediction");
const predictionConfidence = document.getElementById("prediction-confidence");
const confirmationHeading = document.getElementById("confirmation-heading");
const confirmationActions = document.getElementById("confirmation-actions");
const confirmationStatus = document.getElementById("confirmation-status");

const materialSelect = document.getElementById("material-select");
const manualSelection = document.getElementById("manual-selection");

let crafts = [];
let craftIndex = 0;
let currentPrediction = null;

// Switch between scan, confirmation and results
function showStep(step) {
    cameraCard.hidden = step !== "scan";
    confirmation.hidden = step !== "confirm";
    resultsSection.hidden = step !== "results";

    document.querySelectorAll(".step").forEach((element) => {
        element.classList.remove("active");
    });

    document.getElementById("step-" + step).classList.add("active");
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
    } catch (error) {
        statusMessage.textContent = "Unable to access camera.";
    }
});

// Capture and classify image
scanButton.addEventListener("click", () => {
    scanButton.disabled = true;
    statusMessage.textContent = "Scanning...";

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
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
                throw new Error(
                    result.error?.message ||
                    result.error ||
                    "Scan failed."
                );
            }

            showConfirmation(result);
            statusMessage.textContent = "";

        } catch (error) {
            statusMessage.textContent = error.message;
        } finally {
            scanButton.disabled = false;
        }
    }, "image/jpeg");
});

// Display classification
function showConfirmation(result) {
    currentPrediction = result;
    confirmationStatus.textContent = "";

    if (result.status === "uncertain") {
        confirmationHeading.textContent = "What material is your item?";

        prediction.textContent = "Item not identified";
        predictionConfidence.textContent =
            "Select its material below or scan again.";

        materialSelect.value = "";
        confirmationActions.hidden = true;
        manualSelection.hidden = false;
    } else {
        confirmationHeading.textContent = "Is this your item?";

        prediction.textContent = result.item;
        predictionConfidence.textContent =
            Math.round(result.confidence * 100) + "% model confidence";

        materialSelect.value = result.category;
        confirmationActions.hidden = false;
        manualSelection.hidden = true;
    }

    showStep("confirm");
}

// Accept predicted material
document.getElementById("accept-material").addEventListener("click", () => {
    confirmMaterial(currentPrediction.category);
});

// Correct predicted material
document.getElementById("change-material").addEventListener("click", () => {
    confirmationActions.hidden = true;
    manualSelection.hidden = false;
    confirmationStatus.textContent = "";
});

// Confirm manually selected material
document.getElementById("confirm-material").addEventListener("click", () => {
    confirmMaterial(materialSelect.value);
});

function confirmMaterial(category) {
    if (!category) {
        confirmationStatus.textContent = "Please select a material.";
        return;
    }

    // Temporary until the backend confirmation API is ready
    confirmationStatus.textContent =
        "Material confirmed. Recommendations are not available yet.";
}

// Return to camera
async function resetScan() {
    currentPrediction = null;
    confirmationStatus.textContent = "";
    statusMessage.textContent = "";

    showStep("scan");

    if (video.srcObject) {
        try {
            await video.play();
        } catch (error) {
            statusMessage.textContent = "Unable to restart camera.";
        }
    }
}

document.getElementById("rescan-button")
    .addEventListener("click", resetScan);

document.getElementById("new-scan-button")
    .addEventListener("click", resetScan);

// Display recommendations
function displayResults(result) {
    document.getElementById("item-name").textContent = result.item;

    document.getElementById("material").textContent =
        "Material: " + result.material;

    document.getElementById("confidence").textContent =
        result.confidence == null
            ? ""
            : "Confidence: " + Math.round(result.confidence * 100) + "%";

    document.getElementById("bin").textContent = result.disposal.bin;

    document.getElementById("instructions").textContent =
        result.disposal.instructions;

    crafts = result.crafts || [];
    craftIndex = 0;

    displayCraft();
    showStep("results");
}

// Display craft idea
function displayCraft() {
    if (crafts.length === 0) {
        document.getElementById("craft-title").textContent =
            "No craft ideas available";

        document.getElementById("craft-description").textContent = "";
        document.getElementById("craft-count").textContent = "0 of 0";
        return;
    }

    const craft = crafts[craftIndex];

    document.getElementById("craft-title").textContent = craft.title;

    document.getElementById("craft-description").textContent =
        craft.description;

    document.getElementById("craft-count").textContent =
        (craftIndex + 1) + " of " + crafts.length;
}

// Navigate between craft ideas
function changeCraft(direction) {
    if (crafts.length > 0) {
        craftIndex =
            (craftIndex + direction + crafts.length) % crafts.length;

        displayCraft();
    }
}

document.getElementById("next-craft").addEventListener("click", () => {
    changeCraft(1);
});

document.getElementById("previous-craft").addEventListener("click", () => {
    changeCraft(-1);
});