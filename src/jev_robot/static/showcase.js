"use strict";

const exampleRoot = "/static/showcase/";
let examples = [], exampleIndex = 0, shownWaypoint = null;
let nextExampleTimer;

function exampleError(message) {
  $("example-error").textContent = message;
  $("example-error").hidden = !message;
}

function playExample() {
  if (!examples.length || $("success-gallery").hidden) return;
  const video = $("example-video");
  video.play().catch(error => {
    if (error.name === "NotAllowedError" && !$("success-gallery").hidden)
      exampleError("浏览器已暂停自动播放，可使用播放器继续。");
  });
}

function setExampleVisibility(visible) {
  $("success-gallery").hidden = !visible;
  if (visible) playExample();
  else $("example-video").pause();
}

function exampleButton(text, parent, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.onclick = action;
  parent.append(button);
  return button;
}

function syncExampleFrame() {
  const episode = examples[exampleIndex];
  if (!episode) return;
  const time = $("example-video").currentTime;
  const wp = episode.waypoints.findLast(step => step.start <= time) || episode.waypoints[0];
  if (shownWaypoint === wp) return;
  shownWaypoint = wp;
  for (const button of $("example-steps").children)
    button.setAttribute("aria-pressed", String(button.dataset.id === wp.id));
  renderWaypointObservations({run: {id: episode.run}, report: {active_waypoint: wp}},
    "example-frames", wp.observations, `${exampleRoot}${episode.slug}/`);
}

function chooseExample(index) {
  clearTimeout(nextExampleTimer);
  exampleIndex = index;
  shownWaypoint = null;
  const episode = examples[index];
  const video = $("example-video");
  exampleError("");
  $("example-task").textContent = episode.title;
  $("example-description").textContent = episode.description;
  $("example-suite").textContent = `${episode.suite} · 官方评测通过`;
  for (const [i, button] of [...$("example-list").children].entries())
    button.setAttribute("aria-pressed", String(i === index));
  $("example-steps").replaceChildren();
  for (const step of episode.waypoints) {
    const button = exampleButton(step.id, $("example-steps"), () => {
      video.currentTime = step.start;
      syncExampleFrame();
    });
    button.dataset.id = step.id;
    button.title = step.observations[0].instruction;
  }
  video.src = `${exampleRoot}${episode.slug}/episode.mp4`;
  video.load();
  syncExampleFrame();
  playExample();
}

async function loadExamples() {
  try {
    const response = await fetch(exampleRoot + "episodes.json");
    if (!response.ok) throw new Error();
    examples = await response.json();
    examples.forEach((episode, index) => exampleButton(episode.title, $("example-list"), () => chooseExample(index)));
    const video = $("example-video");
    video.ontimeupdate = video.onseeked = syncExampleFrame;
    video.onended = () => {
      clearTimeout(nextExampleTimer);
      nextExampleTimer = setTimeout(() => {
        if (video.ended) chooseExample((exampleIndex + 1) % examples.length);
      }, 1500);
    };
    video.onplaying = () => {
      clearTimeout(nextExampleTimer);
      exampleError("");
    };
    video.onerror = () => exampleError("这段录像暂时无法加载，请重新选择案例。");
    chooseExample(0);
  } catch {
    exampleError("成功案例暂时无法加载，请刷新页面。");
  }
}
