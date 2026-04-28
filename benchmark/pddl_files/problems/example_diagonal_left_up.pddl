(define (problem pick_and_place_diagonal_left_up)
  (:domain openreal2sim)
  (:objects
    object_00 - object
    table_center - target
  )
  (:init
    (OnTable object_00)
  )
  (:goal
    (FrontLeftOf object_00 table_center)
  )
)
