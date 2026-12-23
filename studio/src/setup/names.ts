/** Titles of scenes and sensors, from their documents' own names. */
export const fileStem = (path: string) => path.replace(/^.*\/|\.yaml$/g, '');

/** A scene's name up to what qualifies it: "Car park, measured surroundings" is "Car park". */
export const sceneTitle = (name: string) => name.split(/,| \(/)[0]!.trim();

/** A sensor's name without what is in brackets. */
export const sensorTitle = (name: string) => name.replace(/\s*\(.*\)\s*$/, '').trim();
