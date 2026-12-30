// How the part of a picture that is kept is drawn, for one large picture and for several small ones. In the original, what
// is removed is shown as it is: people want to see where the picture is cut off, and that nothing is missing.

const YELLOW = getComputedStyle(document.documentElement).getPropertyValue("--keep").trim();

/**
 * Draws the border `area` of the kept part and the text in it. `scale`: screen pixels for one of the picture.
 * `pointedAt`: the text under the mouse, which a click would keep, or the black box, which a click would take away.
 * `drawing`: the box that is being drawn.
 */
export function drawKept(context, scale, { shape, text, boxes }, area, pointedAt = undefined, drawing = undefined) {
  // What a person covers is dimmed and can still be read here: they have to see whether the box covers all of it
  for (const box of drawing ? [...boxes, drawing] : boxes) {
    const [left, top, right, bottom] = box,
      place = [left, top, right - left, bottom - top];
    context.fillStyle = "rgb(0 0 0 / 60%)";
    context.fillRect(...place);
    context.lineWidth = (box === pointedAt ? 3.5 : 1.8) / scale;
    context.strokeStyle = box === pointedAt || box === drawing ? "#fff" : "#9a9a9a";
    context.strokeRect(...place);
  }
  if (shape)
    for (const [width, color] of [
      [3.5, "rgb(0 0 0 / 55%)"],
      [1.8, YELLOW],
    ]) {
      context.lineWidth = width / scale;
      context.strokeStyle = color;
      context.stroke(area);
    }
  // The border leads around text that is removed. Text that stays has brackets, in all frames of a video, as it stays in
  // all of them. There is no line above or below, which would cover letters of the next line.
  context.strokeStyle = "#ff5a48";
  for (const {
    box: [left, top, right, bottom],
    stays,
  } of text.filter(place => place === pointedAt || (place.inside && place.stays)))
    for (const [x, inward] of [
      [left - 4 / scale, 5 / scale],
      [right + 4 / scale, -5 / scale],
    ]) {
      context.lineWidth = (stays ? 2.8 : 1.4) / scale;
      context.beginPath();
      context.moveTo(x + inward, top);
      for (const [across, down] of [
        [x, top],
        [x, bottom],
        [x + inward, bottom],
      ])
        context.lineTo(across, down);
      context.stroke();
    }
}

/** Draws what the new file shows: black, and the kept part `area` of a picture with this width and height. */
export function drawResult(context, picture, { shape, width, height }, area) {
  context.save();
  context.fillStyle = "#000";
  context.fillRect(0, 0, width, height);
  if (shape) {
    context.clip(area, "evenodd"); // the text that is removed is a hole in the area
    context.drawImage(picture, 0, 0, width, height);
  }
  context.restore();
}

/** Closed lines, each a list of points [x, y], as something a canvas can stroke. */
export function asPath(lines) {
  const path = new Path2D();
  for (const line of lines) {
    line.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
    path.closePath();
  }
  return path;
}
