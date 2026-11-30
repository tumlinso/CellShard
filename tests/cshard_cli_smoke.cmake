execute_process(COMMAND "${fixture_writer}" --fixture-out "${fixture}" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${cli}" cshard inspect "${fixture}"
    OUTPUT_VARIABLE description COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${cli}" cshard read-rows "${fixture}" --start 1 --count 1
    OUTPUT_VARIABLE row COMMAND_ERROR_IS_FATAL ANY)
file(REMOVE "${fixture}")

if(NOT description MATCHES "shape: 2 x 4\nnnz: 4\n")
    message(FATAL_ERROR "Unexpected archive shape or nonzero count\n${description}")
endif()
if(NOT row STREQUAL "rows: 1\ncols: 4\nnnz: 2\nindptr: 0 2\nindices: 1 3\ndata: 3 4\n")
    message(FATAL_ERROR "Unexpected selected row\n${row}")
endif()
