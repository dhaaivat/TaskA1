# Image suitability policy (v1)

**Purpose of the training set:** teach a detector to find the *large, movable household items* in
photos a customer takes of the rooms of their home, so we can estimate move volume.

**An image is suitable when all of these hold:**

1. It is a real photograph (not a drawing, plan, graphic or advert).
2. It shows the inside of a **residential** room.
3. Enough of the room is visible to see furniture in context (not a close-up of one detail).
4. It is not a copy of another image we keep.
5. It shows no identifiable person.

Rules are applied **in the order below; the first rule that matches decides**. Each rule says what
to do with the image, so two people applying it get the same result.

| # | Category | Rule (applies when…) | Action | Why |
|---|---|---|---|---|
| R1 | `not_a_photo` | Floor plan, blueprint, drawing, cartoon, pattern, or a graphic where text/layout dominates (advert, flyer, magazine page, multi-photo collage, product catalogue). | **Remove** | Nothing a customer uploads looks like this; boxes drawn on it teach the wrong thing. |
| R2 | `people` | A person is visible whose face or body would let someone recognise them. People in paintings, posters or on a TV screen don't count. | **Quarantine** (blur, or hold out) | Privacy/GDPR first, model quality second. Not deleted: blurred, it may be usable. |
| R3 | `not_a_home` | Commercial or non-residential space: restaurant, banquet hall, hotel lobby, office, shop, public restroom, commercial kitchen, vehicle/boat interior, building exterior or garden. | **Remove** | Object counts and types differ from homes (40 chairs in a restaurant). A hotel *bedroom* that looks like a home bedroom is **kept**. |
| R4 | `close_up` | One object or detail fills the frame and the room around it can't be seen (open drawer, tap, appliance). | **Remove** | No room context; also not how customers photograph a room. |
| R5 | `watermark` | A stock-photo watermark or text overlay runs across the content (not a small corner logo). | **Remove** | Signals we don't have rights to the image; the model can also learn the overlay. |
| R6 | `duplicate` | Same picture as another image: same bytes, or visually identical (resized, recoloured, re-encoded). Decided by pixels, **never by file name**. | **Keep one** (highest resolution) | Copies inflate the weight of one photo and leak between train and test. |
| R7 | `wrong_folder` | The room shown is clearly a different room type from its folder. | **Relabel** | Folder labels feed room-level priors and stratified splits. Open-plan spaces keep their folder. |
| K1 | `empty_room` | A real home room with no movable furniture. | **Keep as negative**, cap at ~5% of training images | The detector must learn to say "nothing here" (see report). |
| K2 | `render` | A computer-generated interior that otherwise passes R1–R7. | **Keep, tag** | Same objects, different look; the tag allows an ablation later. |
| K3 | `black_and_white` | Greyscale photo. | **Keep, tag** | Shapes still valid; colour cues missing. |

**Same room, different angle** is *not* a duplicate: both photos are kept, but they get the same
**group id**, and a whole group always goes into one split (train, val or test).

**When unsure:** the automatic pipeline only acts on confident scores. The uncertain band goes to a
person, who applies this table. If the table doesn't decide it, the case is logged and the rule
gets updated: the policy is versioned and the borderline examples are kept with it.
