const video = document.getElementById("camera");
const canvas = document.getElementById("canvas");
const startButton = document.getElementById("start-camera");
const scanButton = document.getElementById("scan-button");
const statusMessage = document.getElementById("status");

let crafts = [];
let craftIndex = 0;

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

// Capture and send an image to Flask
scanButton.addEventListener("click", () => {
    scanButton.disabled = true;
    statusMessage.textContent = "Scanning...";

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
        try {
            if (!blob) {
                throw new Error("Unable to capture image");
            }

            const formData = new FormData();
            formData.append("image", blob, "capture.jpg");

            const response = await fetch("/results", {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                throw new Error("Scan failed");
            }

            const result = await response.json();
            displayResults(result);
            statusMessage.textContent = "Scan complete!";
        } catch (error) {
            statusMessage.textContent = "Unable to scan item.";
        } finally {
            scanButton.disabled = false;
        }
    }, "image/jpeg");
});

function displayResults(result) {
    document.getElementById("item-name").textContent = result.item;
    document.getElementById("material").textContent =
        "Material: " + result.material;
    document.getElementById("confidence").textContent =
        "Confidence: " + Math.round(result.confidence * 100) + "%";
    document.getElementById("bin").textContent = result.disposal.bin;
    document.getElementById("instructions").textContent =
        result.disposal.instructions;

    crafts = result.crafts || [];
    craftIndex = 0;

    displayCraft();
    document.getElementById("results").hidden = false;
}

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