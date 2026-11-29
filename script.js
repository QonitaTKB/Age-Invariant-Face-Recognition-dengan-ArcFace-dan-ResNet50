function previewImage(input, previewId, textId) {
    let file = input.files[0]
    if (!file) return

    // Validasi tipe file di frontend sebelum kirim ke server
    if (!file.type.startsWith("image/")) {
        alert("File harus berupa gambar (JPG, PNG, dll)")
        input.value = ""
        return
    }

    let reader = new FileReader()
    reader.onload = function(e) {
        let img = document.getElementById(previewId)
        let text = document.getElementById(textId)
        img.src = e.target.result
        img.style.display = "block"
        text.style.display = "none"
    }
    reader.readAsDataURL(file)
}

function resetForm() {
    document.getElementById("img1").value = ""
    document.getElementById("img2").value = ""

    document.getElementById("preview1").style.display = "none"
    document.getElementById("preview2").style.display = "none"

    document.getElementById("text1").style.display = "block"
    document.getElementById("text2").style.display = "block"

    document.getElementById("decision").innerText = "-"
    document.getElementById("decision").className = ""   // reset warna
    document.getElementById("similarity").innerText = "-"
}

async function verifyFace() {
    let img1 = document.getElementById("img1").files[0]
    let img2 = document.getElementById("img2").files[0]

    if (!img1 || !img2) {
        alert("Upload 2 gambar dulu!")
        return
    }

    // Tampilkan loading state
    let decisionEl = document.getElementById("decision")
    let similarityEl = document.getElementById("similarity")
    decisionEl.innerText = "Processing..."
    decisionEl.className = ""
    similarityEl.innerText = "..."

    let formData = new FormData()
    formData.append("image1", img1)
    formData.append("image2", img2)

    try {
        let response = await fetch("/verify", {
            method: "POST",
            body: formData
        })

        let data = await response.json()

        // Tangani error dari backend (400 / 422)
        if (!response.ok || data.error) {
            decisionEl.innerText = "Error"
            decisionEl.className = "result-error"
            similarityEl.innerText = data.error || "Terjadi kesalahan"
            return
        }

        // Tampilkan hasil dengan warna berbeda
        decisionEl.innerText = data.decision
        decisionEl.className = data.decision === "Same Person"
            ? "result-same"
            : "result-different"

        similarityEl.innerText = data.cosine_similarity.toFixed(4)

    } catch (err) {
        // Gagal koneksi ke server
        decisionEl.innerText = "Error"
        decisionEl.className = "result-error"
        similarityEl.innerText = "Tidak dapat terhubung ke server"
    }
}