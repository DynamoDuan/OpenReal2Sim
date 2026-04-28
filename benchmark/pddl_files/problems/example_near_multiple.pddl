(define (problem pick_and_place_near_multiple)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    bottle_01 - target
    can_01 - target
    can_02 - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (And
      (Near object_00 bottle_01)
      (Near object_00 can_01)
      (Near object_00 can_02)
    )
  )
)
