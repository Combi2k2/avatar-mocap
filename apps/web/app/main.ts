// The capture page. Each part wires its own controls when imported; this starts them.
//   state          what the parts share
//   live           the source (camera or video file) and each tracked frame
//   character      each person's character, the main one's bone mapping, the crowd in the camera view
//   face           the user's face model and the character's face
import { loadFaceModel } from './face';
import { startCharacters } from './character';
import { listCameras } from './live';
import { readLogs, renderSummary } from './summary';
import { element } from './state';

const PRIVACY_STORE = 'avatar-mocap-privacy-seen';

loadFaceModel();
startCharacters();

element<HTMLInputElement>('logs').addEventListener('change', async ({ target }) => {
    const { files } = target as HTMLInputElement;
    if (files?.length) renderSummary(element('summary'), await readLogs(files));
});

// Privacy notice: shown until the user has read it once.
const privacy = element('privacy');
try {
    if (localStorage.getItem(PRIVACY_STORE)) privacy.hidden = true;
} catch {
    // Show it every time.
}
element('privacy-ok').addEventListener('click', () => {
    privacy.hidden = true;
    try {
        localStorage.setItem(PRIVACY_STORE, '1');
    } catch {
        // Fine for this visit.
    }
});

void listCameras();
