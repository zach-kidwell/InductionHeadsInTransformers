const button = document.querySelector("button");
const head = document.getElementById("head");
const note = document.getElementById("note");

function show(example) {
    const tokens = example.tokens;
    document.getElementById("tokens").innerHTML =
        tokens.slice(0, 3).join(" ") + " <mark>" + tokens[3] + "</mark> " +
        tokens.slice(4).join(" ") + "<br>" + tokens.slice(0, 3).join(" ") + " ?";
    document.getElementById("target").textContent = tokens[3];

    const results = document.getElementById("results");
    results.replaceChildren();
    for (const [name, key] of [["Original", "full"], ["Disabled", head.value]]) {
        const [guess, probability] = example[key];
        const row = results.insertRow();
        row.insertCell().textContent = name;
        row.insertCell().textContent = guess;
        row.insertCell().textContent = probability.toFixed(2) + "%";
    }
    document.getElementById("example").hidden = false;
}

async function start() {
    const response = await fetch("examples.json");
    const examples = await response.json();
    let i = 0;
    show(examples[i]);
    note.textContent = "Showing saved predictions from the trained PyTorch model.";
    button.disabled = false;
    button.onclick = function () {
        i = (i + 1) % examples.length;
        show(examples[i]);
    };
    head.onchange = () => show(examples[i]);
}

start().catch(() => {
    note.textContent = "Could not load the examples. Try refreshing the page.";
});
