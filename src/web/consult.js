const form = document.getElementById("consult-form");
const fileInput = document.getElementById("consult-file");
const noteInput = document.getElementById("consult-note");
const submitButton = document.getElementById("consult-submit");
const errorBox = document.getElementById("consult-error");
const result = document.getElementById("consult-result");
const image = document.getElementById("consult-image");
const message = document.getElementById("consult-message");
const leaves = document.getElementById("consult-leaves");
const queries = document.getElementById("consult-queries");
const citations = document.getElementById("consult-citations");

function showError(text) {
  errorBox.hidden = false;
  errorBox.textContent = text;
  result.hidden = true;
}

function fillList(node, items, renderItem) {
  node.replaceChildren();
  if (items.length === 0) {
    const empty = document.createElement("li");
    empty.textContent = "Нет";
    node.append(empty);
    return;
  }
  for (const item of items) {
    node.append(renderItem(item));
  }
}

function renderConsult(payload) {
  errorBox.hidden = true;
  result.hidden = false;
  message.textContent = payload.message;
  if (payload.status === "diagnosed" && payload.annotated_image_base64) {
    image.hidden = false;
    image.src = `data:image/png;base64,${payload.annotated_image_base64}`;
  } else {
    image.hidden = true;
    image.removeAttribute("src");
  }
  fillList(leaves, payload.leaves, (leaf) => {
    const item = document.createElement("li");
    item.className = leaf.advice;
    item.textContent = `${leaf.label} ${leaf.confidence.toFixed(2)} · ${leaf.advice} · модель ${leaf.model_version}`;
    return item;
  });
  fillList(queries, payload.queries, (query) => {
    const item = document.createElement("li");
    item.textContent = query;
    return item;
  });
  fillList(citations, payload.citations, (hit) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = hit.source_url;
    link.textContent = `${hit.crop} / ${hit.disease} / ${hit.section}`;
    item.append(link);
    return item;
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const selected = fileInput.files && fileInput.files[0];
  if (!selected) {
    showError("Выберите фото.");
    return;
  }
  const formData = new FormData();
  formData.append("file", selected);
  formData.append("note", noteInput.value);
  submitButton.disabled = true;
  try {
    const response = await fetch("/api/v1/consult", { method: "POST", body: formData });
    const body = await response.json();
    if (!response.ok) {
      showError(typeof body.detail === "string" ? body.detail : "Сервис недоступен");
      return;
    }
    renderConsult(body);
  } catch (error) {
    showError("Не удалось дождаться ответа.");
  } finally {
    submitButton.disabled = false;
  }
});
