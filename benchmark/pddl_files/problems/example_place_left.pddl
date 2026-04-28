(define (problem pick_and_place_left)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    table_center - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (LeftOf object_00 table_center)
  )
)
