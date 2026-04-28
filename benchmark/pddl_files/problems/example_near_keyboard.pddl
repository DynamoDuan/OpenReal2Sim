(define (problem pick_and_place_near_keyboard)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    keyboard_01 - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (Near object_00 keyboard_01)
  )
)
