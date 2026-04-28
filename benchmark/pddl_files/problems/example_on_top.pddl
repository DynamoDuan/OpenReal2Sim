(define (problem pick_and_place_on_top)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    mousepad_01 - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (OnTopOf object_00 mousepad_01)
  )
)
